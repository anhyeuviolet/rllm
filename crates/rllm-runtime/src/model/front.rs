//! The front: a thread of its own that owns a band of layers `0..k` on a second card and reads
//! those layers of every chunk of a prompt ahead of the main model, which reads layers `k..` of the
//! same chunk from what the front hands over. After the prompt the session of the main model holds
//! the bytes that a read on one card leaves.
//!
//! What goes over, per chunk ([`Model::hand_over`]): the hidden rows after layer `k - 1`; the new
//! KV rows of every QSA layer of the band, in every paged array; and the band's part of the arrays
//! that every chunk writes over (`Session::recurrent`). Nothing else: the ids, the PLE rows and the
//! RoPE stay on the side that uses them, and each side steps its own n-gram history.
//!
//! The rules of the pipe, by the numbers that comments elsewhere name:
//! 1. Two hand-over slots of page-locked memory, portable to both contexts. Chunk `c` goes
//!    through slot `c mod 2`. Only the engine thread allocates and frees them; the reader thread
//!    holds their addresses.
//! 2. An order carries the chunk, the tokens read before it, its tokens and its slot. The orders
//!    of chunks 0 and 1 go when a prompt opens. The order of chunk `c + 2` goes only once the copy
//!    of chunk `c` out of its slot is over on the main stream, and the engine thread waits for that
//!    only after it queued layers `k..` of chunk `c`.
//! 3. The engine thread reads slot `c` only after "chunk `c` done", which the reader sends after
//!    its streams are idle.
//! 4. Every wait of the engine thread has a deadline ([`TIMEOUT`], or [`TIMEOUT_ENV`]). On a
//!    timeout or an error of the reader the front is dead, and later prompts read on one card. The
//!    prompt that met the fault reads on one card from there, bit for bit: no fault of the front
//!    reaches the caller of [`Model::read`]. All the waits of one call of [`Model::read`] share one
//!    deadline, and a call whose waits ran into it reads nothing more: the next call reads the
//!    chunk on one card. So the others that the engine steps stand still for one deadline at most,
//!    not for a deadline and a chunk.
//! 5. Each thread binds one context for life.
//! 6. Both sides compare the sizes of what goes over before anything is read: once when the front
//!    is attached, which refuses it for good, and again on the reader when a prompt opens.
//! 7. Teardown: the engine thread synchronizes its stream, tells the reader to stop and waits for
//!    it until the deadline. A reader that does not stop is left behind, and its slots are never
//!    freed.
//!
//! Every message to the reader but `Stop` gets exactly one answer, so the engine thread always
//! knows how many are still on their way. A prompt that is let go (cancelled, refused, failed)
//! is named in a tag that both threads share: the reader reads no order of it any more, and lets
//! its session go.
use super::*;
use crate::{
    prefix::{BLOCK, Block, Snapshot},
    prompt_image::ChunkImages,
};
use rllm_cuda::MappedPinnedBuffer;
#[cfg(any(test, feature = "testing"))]
use std::sync::Mutex;
use std::{
    collections::VecDeque,
    ffi::c_void,
    fmt,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError},
    thread::JoinHandle,
};

/// How long the engine thread waits for the front at most, by default.
pub const TIMEOUT: Duration = Duration::from_secs(30);
/// Milliseconds that replace [`TIMEOUT`].
pub const TIMEOUT_ENV: &str = "RLLM_FRONT_TIMEOUT_MS";

/// One thing that a chunk hands over, by the layer it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Piece {
    /// The hidden rows after the last layer of the band.
    Hidden,
    /// The new rows of one paged KV array of a QSA layer, such as [`kv::KEYS`].
    Kv { layer: usize, array: usize },
    /// The convolution state of a DeltaNet layer.
    Conv(usize),
    /// The recurrent state of a DeltaNet layer.
    State(usize),
    /// The tokens of a QSA layer that do not fill a group of the index yet.
    Tail(usize),
    /// The history of the PLE layer.
    PleHistory,
}

impl Piece {
    /// The layer it belongs to. None for the hidden rows and the PLE history.
    fn layer(self) -> Option<usize> {
        match self {
            Self::Kv { layer, .. } | Self::Conv(layer) | Self::State(layer) | Self::Tail(layer) => {
                Some(layer)
            }
            Self::Hidden | Self::PleHistory => None,
        }
    }
}

impl fmt::Display for Piece {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hidden => f.write_str("hidden"),
            Self::Kv { layer, array } => write!(f, "{layer:02}.kv{array}"),
            Self::Conv(layer) => write!(f, "{layer:02}.conv"),
            Self::State(layer) => write!(f, "{layer:02}.state"),
            Self::Tail(layer) => write!(f, "{layer:02}.tail"),
            Self::PleHistory => f.write_str("ple.history"),
        }
    }
}

/// What a band hands over for a chunk, and what it holds, as the front reported when it was ready.
#[derive(Debug, Clone)]
pub struct BandInfo {
    checkpoint: Arc<Checkpoint>,
    /// Layers `0..layers`.
    pub layers: usize,
    /// As [`Model::verified_hashes`] of the band, and the copies of weights that it placed.
    pub verified_hashes: usize,
    pub copies: usize,
    /// As [`Model::weight_bytes`] of the band.
    pub weight_bytes: Vec<(String, usize, u64)>,
    /// Bytes of each piece for a full chunk of [`PREFILL_CHUNK`] tokens.
    pub hand_over: Vec<(Piece, usize)>,
}

/// What the reader took for one chunk, while probing. Zero otherwise.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReaderProbe {
    /// Staging on the host: ids, PLE rows, RoPE.
    pub stage: Duration,
    /// Layers `0..k`, the streams idle at either end.
    pub layers: Duration,
    /// The copy of the hand-over into its slot, and the wait for it.
    pub copy_down: Duration,
    /// The order came with positions of its own (a prompt with images), and with these many rows of
    /// image vectors. False and 0 for text, whose orders carry nothing new.
    pub positions: bool,
    pub image_rows: usize,
}

/// One chunk that went through the front, while probing.
#[derive(Debug, Clone, Copy)]
pub struct PipeProbe {
    pub chunk: usize,
    pub tokens: usize,
    /// The engine thread waited so long for "chunk done".
    pub wait: Duration,
    /// The copy out of the slot to the main card, both streams idle at either end.
    pub copy_up: Duration,
    /// Layers `k..` on the main card, both streams idle at either end.
    pub back: Duration,
    pub reader: ReaderProbe,
}

/// What a prompt read through [`Model::read`] did, for a caller to print: [`Session::read_report`]
/// of its session, and [`Model::last_read`] of the last prompt. The probes are there only while
/// [`Model::probe`] is on, which costs waits for the card.
#[derive(Debug, Clone, Default)]
pub struct ReadReport {
    /// Chunks of the prompt that the front read. 0 for a prompt read on one card.
    pub piped: usize,
    /// Tokens before the first piped chunk that the band took from the kept prefixes.
    pub seeded: usize,
    /// The prompt went through the front and read its last chunks on one card after a fault.
    pub fell_back: bool,
    /// One for every piped chunk, while probing.
    pub chunks: Vec<PipeProbe>,
    /// While probing, host time outside the layers: staging the chunks, queuing the head, and the
    /// wait for the card at the end of the prompt.
    pub stage: Duration,
    pub head: Duration,
    pub final_wait: Duration,
}

impl ReadReport {
    pub(super) fn clear(&mut self) {
        self.piped = 0;
        self.seeded = 0;
        self.fell_back = false;
        self.chunks.clear();
        self.stage = Duration::ZERO;
        self.head = Duration::ZERO;
        self.final_wait = Duration::ZERO;
    }
}

/// Why a prompt read on one card while a front was attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassedBy {
    /// A new prompt of two chunks or less.
    Short,
    /// A prompt that restored its start from the kept prefixes, and whose rest is too short to
    /// seed the band for ([`SEED_MIN_CHUNKS`]).
    RestoredShort,
    /// The band said no to it, or was busy with what earlier prompts left.
    Refused,
    /// The front is dead.
    Dead,
    /// The caller turned the front off, for this prompt ([`Session::set_pipe`]) or for all.
    Off,
    /// Its session closed before the thread of the main model heard the band say "opened": by the
    /// order of what that thread saw, not by when the band answered.
    Cancelled,
    /// It opened while no front was attached, on a model that had one, and a try to bring it back
    /// was under way. Without a try under way such a prompt counts as `dead`.
    Reviving,
    /// It is read between two chunks of another prompt, for which the front may be at work
    /// ([`Session::set_between`]). A front that is off for all counts it as `off`, and one that is
    /// dead or comes back as any other prompt.
    Between,
}

impl PassedBy {
    pub const ALL: [Self; 8] = [
        Self::Short,
        Self::RestoredShort,
        Self::Refused,
        Self::Dead,
        Self::Off,
        Self::Cancelled,
        Self::Reviving,
        Self::Between,
    ];
    /// The length of [`PassedBy::ALL`] and of the arrays of [`FrontCounters`].
    pub const COUNT: usize = Self::ALL.len();
    /// As `/metrics` labels it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Short => "short",
            Self::RestoredShort => "restored_short",
            Self::Refused => "refused",
            Self::Dead => "dead",
            Self::Off => "off",
            Self::Cancelled => "cancelled",
            Self::Reviving => "reviving",
            Self::Between => "between",
        }
    }
}

/// What a front did since it was made, for `/metrics`. Every prompt read while the front was
/// attached counts once: in `prompts` if it opened on the front, or in `passed_by` under one
/// reason. A prompt that opened on the front and fell back to one card counts in `prompts` and in
/// `fell_back`. Each counts only once what became of it is known, so no number here ever goes down.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrontCounters {
    /// Alive and on.
    pub up: bool,
    pub layers: usize,
    /// Prompts that opened on the front: the band said it holds them, or they were let go before
    /// it said anything (cancelled, the front failed, read to their end). A prompt that the band
    /// refused counts in `passed_by` as `refused` instead, and one that never reached the band
    /// (an order that could not be sent) as `dead`.
    pub prompts: u64,
    /// Tokens that the front read, chunk by chunk.
    pub tokens: u64,
    /// Tokens that the band took from the kept prefixes before it read the rest of a prompt.
    pub seeded_tokens: u64,
    /// Prompts read on one card, by [`PassedBy`] as the index, and their tokens.
    pub passed_by: [u64; PassedBy::COUNT],
    pub passed_by_tokens: [u64; PassedBy::COUNT],
    /// Prompts that opened on the front and read their last chunks on one card after a fault.
    pub fell_back: u64,
    /// Time the engine thread waited for chunks of the front.
    pub wait: Duration,
    /// Weights of the band and the high-water marks of its workspace, state and KV, as of its last
    /// answer. The memory that the driver takes besides is not in it.
    pub band_peak_bytes: u64,
    // The waits, and what became of the fronts of this model.
    /// Waits for "chunk done", one a chunk: `wait` is their sum.
    pub waits: u64,
    /// Of those, the waits for chunk 0 of a prompt, and their sum.
    pub waits_first: u64,
    pub wait_first: Duration,
    /// The longest single wait. In a total of several fronts, the longest of all.
    pub wait_longest: Duration,
    /// KV pages that the band had mapped at its last answer ([`Front::band_kv_pages`]). Of the
    /// front attached now: 0 without one.
    pub band_kv_pages: usize,
    /// Fronts that died, and of those the ones whose reader did not stop (`hung`). Only the total
    /// of the model counts them.
    pub deaths: u64,
    pub hangs: u64,
    /// Tries to bring a dead front back, and those that worked.
    pub revive_tries: u64,
    pub revives: u64,
}

/// What the front of a server is doing, as `rllm:front_state` and `/health` name it.
/// [`Model::front_state`] gives `live`, `off`, `dead`, `hung` and `reviving` once a front was
/// attached; the server decides the others before any front is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrontState {
    /// Attached, alive and on: long prompts go through it.
    Live,
    /// No second card by choice (`--single-gpu`), or a front that its caller turned off.
    Off,
    /// No card besides the main one.
    Absent,
    /// A card large enough, but held by others.
    Busy,
    /// No card large enough for the band and the reserve.
    TooSmall,
    /// The band did not load or warm up when the server started.
    Failed,
    /// The front died, and no try to bring it back is under way.
    Dead,
    /// The reader of a front that died has not stopped: it holds its band and context.
    Hung,
    /// A try to bring a dead front back is under way.
    Reviving,
}

impl FrontState {
    pub const ALL: [Self; 9] = [
        Self::Live,
        Self::Off,
        Self::Absent,
        Self::Busy,
        Self::TooSmall,
        Self::Failed,
        Self::Dead,
        Self::Hung,
        Self::Reviving,
    ];
    /// As `/metrics` labels it and `/health` says it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Off => "off",
            Self::Absent => "absent",
            Self::Busy => "busy",
            Self::TooSmall => "too_small",
            Self::Failed => "failed",
            Self::Dead => "dead",
            Self::Hung => "hung",
            Self::Reviving => "reviving",
        }
    }
}

/// The default of `--front-hang-ms`: a reader busy so long with no prompt waiting for it hangs. Ten
/// deadlines of the server, and far past the longest work a reader does unasked: the seed of a
/// prompt of 255K, 2.78 GB.
pub const HANG: Duration = Duration::from_secs(10);
/// `W`: the deadline of the warm-up of a front that comes back, never below the deadline of the
/// front that died. Its first chunks pay what comes only once, so the deadline of the server could
/// fail it for nothing; the 30 s of the runtime would hold every session for as long if the new
/// band hangs. Twice the slowest call of a warm-up measured on an RTX 4060 Ti with a band just
/// loaded: 645 ms.
pub const WARM_UP_TIMEOUT: Duration = Duration::from_millis(2 * 645);
/// Tokens of the session of the warm-up of the server: three chunks, the last of one token.
pub const WARM_UP_TOKENS: usize = 2 * PREFILL_CHUNK + 1;
/// The first try to bring a dead front back, after its death; each later one twice as far.
pub const REVIVE_FIRST: Duration = Duration::from_secs(30);
/// Tries in any hour, at most.
pub const REVIVES_PER_HOUR: usize = 3;
/// How often an engine thread with nothing to do calls [`Model::tend_front`], while a front is or
/// was attached: the hang and the tries must not wait for the next request.
pub const TEND: Duration = Duration::from_millis(100);
/// How long a loaded band waits for the prompts on their way to end, at most, while no new
/// prompt opens. Past it the try ends and counts as one that failed.
pub const HOLD: Duration = Duration::from_secs(60);

/// When a dead front is tried again: try `k` after a death at `death + first × 2^(k-1)`, so 30, 60
/// and 120 s after it, and at most `per_hour` tries in any hour, whatever died in between. The
/// clock comes in, for tests.
#[derive(Debug, Clone)]
pub struct Backoff {
    pub first: Duration,
    pub per_hour: usize,
    /// The death that the tries are for.
    died: Option<Instant>,
    /// Tries since that death.
    tries: u32,
    /// The last tries, at most `per_hour`.
    recent: VecDeque<Instant>,
}

const HOUR: Duration = Duration::from_secs(3600);

impl Backoff {
    pub fn new(first: Duration, per_hour: usize) -> Self {
        Self {
            first,
            per_hour,
            died: None,
            tries: 0,
            recent: VecDeque::new(),
        }
    }
    /// The front died at `now`. The tries count from 1 again; the hour does not start again.
    pub fn died(&mut self, now: Instant) {
        self.died = Some(now);
        self.tries = 0;
    }
    /// When the next try may start. None while nothing is dead, or with no try an hour.
    pub fn next(&self) -> Option<Instant> {
        let died = self.died?;
        if self.per_hour == 0 {
            return None;
        }
        let doubled = died + self.first.saturating_mul(1 << self.tries.min(20));
        let hourly = match self.recent.front() {
            Some(&oldest) if self.recent.len() >= self.per_hour => oldest + HOUR,
            _ => doubled,
        };
        Some(doubled.max(hourly))
    }
    pub fn due(&self, now: Instant) -> bool {
        self.next().is_some_and(|at| now >= at)
    }
    /// A try starts at `now`.
    pub fn tried(&mut self, now: Instant) {
        self.tries += 1;
        self.recent.push_back(now);
        while self.recent.len() > self.per_hour {
            self.recent.pop_front();
        }
    }
    /// The try worked: nothing is dead any more.
    pub fn revived(&mut self) {
        self.died = None;
        self.tries = 0;
    }
}

/// How [`Model::tend_front`] brings a dead front back.
#[derive(Debug, Clone)]
pub struct Revive {
    /// The checkpoint and the manifest of the band, as for [`Front::open_with`].
    pub dir: PathBuf,
    pub manifest_dir: PathBuf,
    /// The band as the server opened the first one. `timeout` is not used: the new front takes the
    /// deadline, the hang and the switch of the one that died.
    pub options: FrontOptions,
    pub backoff: Backoff,
    /// `W`, at least the deadline of the front that died.
    pub warm_up: Duration,
    /// [`HOLD`].
    pub hold: Duration,
}

impl Revive {
    /// With [`REVIVE_FIRST`], [`REVIVES_PER_HOUR`], [`WARM_UP_TIMEOUT`] and [`HOLD`].
    pub fn new(dir: PathBuf, manifest_dir: PathBuf, options: FrontOptions) -> Self {
        Self {
            dir,
            manifest_dir,
            options,
            backoff: Backoff::new(REVIVE_FIRST, REVIVES_PER_HOUR),
            warm_up: WARM_UP_TIMEOUT,
            hold: HOLD,
        }
    }
}

/// What [`Model::tend_front`] asks of the engine thread for the next step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontTurn {
    /// Nothing: step as always.
    Idle,
    /// A band is loaded for a dead front. Open no new prompt; those on their way read to their
    /// end. The next turns say when.
    Hold,
    /// The new front is attached, with the deadline `W`, and no prompt is on its way. Warm it up
    /// now, before any other prompt, then say how it went with [`Model::front_warmed`].
    /// Each turn returns this again until then, including turns between warm-up chunks.
    WarmUp,
}

impl FrontCounters {
    fn pass_by(&mut self, why: PassedBy, tokens: usize) {
        let i = why as usize;
        self.passed_by[i] += 1;
        self.passed_by_tokens[i] += tokens as u64;
    }

    /// One wait for "chunk done" of chunk `chunk` of a prompt.
    fn waited(&mut self, chunk: usize, wait: Duration) {
        self.wait += wait;
        self.waits += 1;
        if chunk == 0 {
            self.wait_first += wait;
            self.waits_first += 1;
        }
        self.wait_longest = self.wait_longest.max(wait);
    }

    /// Adds what `other` counted to this, so that no counter of `/metrics` goes down when a front
    /// goes: the counters, and the longest wait of both. The gauges stay.
    fn add(&mut self, other: &Self) {
        let Self {
            up: _,
            layers: _,
            prompts,
            tokens,
            seeded_tokens,
            passed_by,
            passed_by_tokens,
            fell_back,
            wait,
            band_peak_bytes: _,
            waits,
            waits_first,
            wait_first,
            wait_longest,
            band_kv_pages: _,
            deaths,
            hangs,
            revive_tries,
            revives,
        } = other;
        self.prompts += *prompts;
        self.tokens += *tokens;
        self.seeded_tokens += *seeded_tokens;
        for i in 0..PassedBy::COUNT {
            self.passed_by[i] += passed_by[i];
            self.passed_by_tokens[i] += passed_by_tokens[i];
        }
        self.fell_back += *fell_back;
        self.wait += *wait;
        self.waits += *waits;
        self.waits_first += *waits_first;
        self.wait_first += *wait_first;
        self.wait_longest = self.wait_longest.max(*wait_longest);
        self.deaths += *deaths;
        self.hangs += *hangs;
        self.revive_tries += *revive_tries;
        self.revives += *revives;
    }

    /// Adds what the warm-up counted to the server's base. Keep the gauges, the longest
    /// wait and the counts of deaths, hangs and revivals as they were.
    pub fn add_warm_up(&mut self, before: &Self, after: &Self) {
        let Self {
            up: _,
            layers: _,
            prompts,
            tokens,
            seeded_tokens,
            passed_by,
            passed_by_tokens,
            fell_back,
            wait,
            band_peak_bytes: _,
            waits,
            waits_first,
            wait_first,
            wait_longest: _,
            band_kv_pages: _,
            deaths: _,
            hangs: _,
            revive_tries: _,
            revives: _,
        } = after;
        self.prompts += prompts.saturating_sub(before.prompts);
        self.tokens += tokens.saturating_sub(before.tokens);
        self.seeded_tokens += seeded_tokens.saturating_sub(before.seeded_tokens);
        for i in 0..PassedBy::COUNT {
            self.passed_by[i] += passed_by[i].saturating_sub(before.passed_by[i]);
            self.passed_by_tokens[i] +=
                passed_by_tokens[i].saturating_sub(before.passed_by_tokens[i]);
        }
        self.fell_back += fell_back.saturating_sub(before.fell_back);
        self.wait += wait.saturating_sub(before.wait);
        self.waits += waits.saturating_sub(before.waits);
        self.waits_first += waits_first.saturating_sub(before.waits_first);
        self.wait_first += wait_first.saturating_sub(before.wait_first);
    }
}

/// A prompt that restored its start from the kept prefixes pipes its rest only when the rest has at
/// least so many chunks. On paper three chunks already gain: the first one waits about 55 ms for
/// the band, each further one saves 35 to 40 ms. The number that counts is measured: the smallest
/// rest whose median with the front is at least 2% faster than without, for it and every longer
/// rest.
pub const SEED_MIN_CHUNKS: usize = 3;

/// What a test leaves out of the pipe or breaks in it, to see that the comparison notices.
#[cfg(any(test, feature = "testing"))]
#[derive(Debug)]
pub enum Poke {
    /// Neither side hands over the KV rows of this layer.
    KvOf(usize),
    /// Neither side hands over this piece.
    LeaveOut(Piece),
    /// One value of the first hidden row changes in the slot before it goes up.
    HiddenRow,
    /// The reader fails at this chunk.
    FailAt(usize),
    /// The reader answers nothing until the sender of this goes, and then stops.
    NeverAnswer(Receiver<()>),
    /// Rule 2 broken: the order of chunk `c + 2` goes as soon as chunk `c` is done, and the copy of
    /// chunk `c` waits until the reader has written chunk `c + 2` over it.
    BreakRule2,
    /// The reader refuses the next prompt when it opens, as a band without room would.
    Refuse,
    /// The order that goes after this chunk is read fails on the engine thread, as an order to a
    /// reader that is gone would.
    OrderFailsAfter(usize),
    /// The band fills its recurrent arrays with this byte before it is seeded, and leaves this out
    /// of the seed.
    Seed {
        fill: Option<u8>,
        leave_out: Option<SeedPart>,
        /// The band reads what it was seeded with back from its card, and refuses the prompt if
        /// any of it differs from the kept prefixes, naming what.
        check: bool,
    },
    /// The band takes this long at least to be seeded, unless its prompt is let go.
    SlowSeed(Duration),
    /// As SlowSeed, but tell the engine thread when the band starts to seed.
    CancelSeed(Duration, Sender<()>),
    /// Tell the test when a slow seed returns because its prompt was let go. Kept beside the poke.
    SeedLeft(Sender<()>),
    /// The reader waits this long before it reads each chunk of the next prompt, also when the
    /// prompt is let go meanwhile: a band busy with what came before.
    SlowChunk(Duration),
    /// Once the next prompt is read and let go, the reader stays busy with the message that lets it
    /// go until the sender of this goes: a band that hangs, or that is only slow, with no prompt
    /// waiting for it.
    BusyOnRelease(Receiver<()>),
    /// Stop before a seed or chunk reply, or report when it has been sent.
    #[cfg(test)]
    Reply {
        chunk: Option<usize>,
        reached: Sender<()>,
        hold: Option<Receiver<()>>,
    },
    /// When it is told to stop, the reader stops only once the sender of this goes: a reader that
    /// outlives the deadline of a drop. Kept beside any other poke.
    LateStop(Receiver<()>),
}

/// What a test leaves out of the seed of a band.
#[cfg(any(test, feature = "testing"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedPart {
    /// The KV arrays of this QSA layer in every block.
    Kv(usize),
    /// This piece of the snapshot.
    Piece(Piece),
    /// The n-gram context.
    Context,
}

/// What neither side hands over. Only tests leave anything out: elsewhere it holds nothing.
#[cfg(any(test, feature = "testing"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Skip {
    kv_of: Option<usize>,
    piece: Option<Piece>,
}

#[cfg(not(any(test, feature = "testing")))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Skip {}

impl Skip {
    #[cfg(any(test, feature = "testing"))]
    fn keeps(self, piece: Piece) -> bool {
        let kv = matches!(piece, Piece::Kv { layer, .. } if Some(layer) == self.kv_of);
        !kv && Some(piece) != self.piece
    }
    #[cfg(not(any(test, feature = "testing")))]
    fn keeps(self, _: Piece) -> bool {
        true
    }
}

/// What a test has the reader do with a prompt. Elsewhere it holds nothing.
#[derive(Debug, Default)]
struct ReaderHooks {
    #[cfg(test)]
    reply: Option<Reply>,
    /// Fail at this chunk.
    #[cfg(any(test, feature = "testing"))]
    fail_at: Option<usize>,
    /// Answer nothing until the sender goes, then stop.
    #[cfg(any(test, feature = "testing"))]
    hang: Option<Receiver<()>>,
    /// Refuse the prompt.
    #[cfg(any(test, feature = "testing"))]
    refuse: bool,
    /// Fill the recurrent arrays of a band that is seeded with this byte first.
    #[cfg(any(test, feature = "testing"))]
    seed_fill: Option<u8>,
    /// Leave this out of the seed.
    #[cfg(any(test, feature = "testing"))]
    seed_skip: Option<SeedPart>,
    #[cfg(any(test, feature = "testing"))]
    slow_seed: Option<Box<SlowSeed>>,
    /// Read the seed back.
    #[cfg(any(test, feature = "testing"))]
    seed_check: bool,
    /// Wait this long before each chunk.
    #[cfg(any(test, feature = "testing"))]
    chunk_delay: Option<Duration>,
    /// Stay busy with the release of the prompt until the sender goes.
    #[cfg(any(test, feature = "testing"))]
    release_hold: Option<Receiver<()>>,
}

#[cfg(any(test, feature = "testing"))]
#[derive(Debug)]
struct SlowSeed {
    delay: Duration,
    started: Option<Sender<()>>,
    left: Option<Sender<()>>,
}

#[cfg(test)]
#[derive(Debug)]
struct Reply {
    chunk: Option<usize>,
    reached: Sender<()>,
    hold: Option<Receiver<()>>,
}

#[cfg(test)]
impl Reply {
    fn before(&self) {
        if let Some(hold) = &self.hold {
            let _ = self.reached.send(());
            let _ = hold.recv();
        }
    }
}

impl ReaderHooks {
    /// Stays busy with the release of the prompt as long as a test says.
    fn hold_release(&mut self) {
        #[cfg(any(test, feature = "testing"))]
        if let Some(hold) = self.release_hold.take() {
            let _ = hold.recv();
        }
    }
    /// Whether the reader is to stop without a word, once a test let go of it.
    fn hangs(&mut self) -> bool {
        #[cfg(any(test, feature = "testing"))]
        if let Some(release) = self.hang.take() {
            let _ = release.recv();
            return true;
        }
        false
    }
    /// Waits as long as a test says before a chunk.
    fn delay_chunk(&self) {
        #[cfg(any(test, feature = "testing"))]
        if let Some(delay) = self.chunk_delay {
            std::thread::sleep(delay);
        }
    }
    /// The error that a test asks for at `chunk`.
    fn fails(&self, chunk: usize) -> Option<String> {
        #[cfg(any(test, feature = "testing"))]
        if self.fail_at == Some(chunk) {
            return Some(format!("the test failed chunk {chunk}"));
        }
        #[cfg(not(any(test, feature = "testing")))]
        let _ = chunk;
        None
    }
    /// Waits as long as a test says before a seed ends, or until `left` says the prompt went.
    fn delay_seed(&self, left: &dyn Fn() -> bool) {
        #[cfg(any(test, feature = "testing"))]
        if let Some(slow) = &self.slow_seed {
            let until = Instant::now() + slow.delay;
            while Instant::now() < until && !left() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        #[cfg(not(any(test, feature = "testing")))]
        let _ = left;
    }
    /// The byte that a test has the recurrent arrays filled with before a seed.
    fn seed_fill(&self) -> Option<u8> {
        #[cfg(any(test, feature = "testing"))]
        return self.seed_fill;
        #[cfg(not(any(test, feature = "testing")))]
        None
    }
    /// Whether a test leaves the KV of this layer out of the seed.
    fn seeds_kv(&self, layer: usize) -> bool {
        #[cfg(any(test, feature = "testing"))]
        return self.seed_skip != Some(SeedPart::Kv(layer));
        #[cfg(not(any(test, feature = "testing")))]
        {
            let _ = layer;
            true
        }
    }
    /// Whether a test leaves this piece of the snapshot out of the seed.
    fn seeds_piece(&self, piece: Piece) -> bool {
        #[cfg(any(test, feature = "testing"))]
        return self.seed_skip != Some(SeedPart::Piece(piece));
        #[cfg(not(any(test, feature = "testing")))]
        {
            let _ = piece;
            true
        }
    }
    /// Whether a test leaves the n-gram context out of the seed.
    fn seeds_context(&self) -> bool {
        #[cfg(any(test, feature = "testing"))]
        return self.seed_skip != Some(SeedPart::Context);
        #[cfg(not(any(test, feature = "testing")))]
        true
    }
    /// The refusal that a test asks for.
    fn refuses(&self) -> Option<String> {
        #[cfg(any(test, feature = "testing"))]
        if self.refuse {
            return Some("the test refused the prompt".into());
        }
        None
    }
}

/// What a band takes from the kept prefixes before it reads the rest of a prompt that restored its
/// start: the blocks and the snapshot that the store holds, shared, and where its own parts lie in
/// them as the main model sees them.
pub(super) struct Seed {
    /// Tokens restored: the first chunk of the band starts here.
    pub(super) tokens: usize,
    pub(super) blocks: Vec<Arc<Block>>,
    pub(super) snapshot: Snapshot,
    /// Bytes of each KV array of a block of the main model. Those of the band come first.
    pub(super) kv_sizes: Vec<usize>,
    /// Where each array of the band that every chunk writes over lies in the snapshot, in the
    /// order of `Session::recurrent_parts`, and its bytes.
    pub(super) pieces: Vec<(Piece, usize, usize)>,
    /// The n-gram context of the snapshot.
    pub(super) context: Vec<i64>,
}

/// Two page-locked buffers through which the reader seeds a band, each with the event of its last
/// copy.
struct SeedBuffers {
    host: [PinnedHostBuf; 2],
    copied: [CuEvent; 2],
    next: usize,
}

impl SeedBuffers {
    fn new(stream: &CudaStream, bytes: usize) -> Result<Self> {
        let ctx = stream.context();
        Ok(Self {
            host: [
                PinnedHostBuf::new(ctx, bytes)?,
                PinnedHostBuf::new(ctx, bytes)?,
            ],
            copied: [CuEvent::blocking(ctx)?, CuEvent::blocking(ctx)?],
            next: 0,
        })
    }

    /// Copies `parts` to the card on `stream`, each to its address, through the next buffer.
    fn up<'b>(
        &mut self,
        stream: &CudaStream,
        parts: impl IntoIterator<Item = (u64, &'b [u8])>,
    ) -> Result<()> {
        let i = self.next;
        self.next = 1 - i;
        // The copy before from this buffer is over.
        self.copied[i].synchronize()?;
        let host = &mut self.host[i];
        let mut at = 0;
        for (address, part) in parts {
            let to = host.as_mut_slice().get_mut(at..at + part.len());
            let to = to.ok_or_else(|| RuntimeError::Invalid("a seed part runs past".into()))?;
            to.copy_from_slice(part);
            memcpy_htod_async(address, to.as_ptr().cast(), part.len(), stream)?;
            at += part.len();
        }
        self.copied[i].record(stream)
    }
}

/// From the engine thread to the reader. Every message but `Stop` gets one answer.
enum ToReader {
    /// A prompt opens, whose session on the band holds up to `tokens` tokens. The reader drops
    /// the session of the one before. With a seed the band takes the start of the prompt from it
    /// first. Answered with `Opened`, or `Failed` without a chunk.
    Open {
        tag: u64,
        tokens: usize,
        sizes: Vec<(Piece, usize)>,
        skip: Skip,
        hooks: ReaderHooks,
        seed: Option<Box<Seed>>,
    },
    /// Answered with `Done` or `Failed` with its chunk.
    Read(Order),
    /// The prompt of this tag, or of an earlier one, is let go. Answered with `Released`.
    Release(u64),
    Stop,
}

/// Read one chunk and hand it over into a slot.
pub(super) struct Order {
    tag: u64,
    chunk: usize,
    past: usize,
    tokens: Vec<u32>,
    /// Of a prompt with images, the positions of the chunk and its part of the vectors, which the
    /// band reads in place of its own positions and of the embedding. None for text.
    images: Option<Arc<ChunkImages>>,
    /// Host address and bytes of the slot.
    slot: usize,
    slot_bytes: usize,
    probe: bool,
}

/// From the reader to the engine thread. Each but `Ready` answers one message, and says how many
/// KV pages the band has mapped.
enum FromReader {
    Ready(std::result::Result<BandInfo, String>),
    Opened {
        tag: u64,
        pages: usize,
        peak: [usize; 3],
    },
    Done {
        tag: u64,
        chunk: usize,
        bytes: usize,
        probe: ReaderProbe,
        peak: [usize; 3],
        pages: usize,
        /// The prompt was let go before the chunk was read to its end.
        late: bool,
    },
    /// Without a chunk the open was refused.
    Failed {
        tag: u64,
        chunk: Option<usize>,
        error: String,
        pages: usize,
    },
    /// A read after a refusal or cancellation did no work.
    Skipped {
        pages: usize,
    },
    Released {
        pages: usize,
    },
}

/// A chunk that the reader handed over.
struct Done {
    chunk: usize,
    bytes: usize,
    probe: ReaderProbe,
}

/// Why a prompt does not go on through the front. Every one leaves it to one card.
#[derive(Debug)]
pub(super) enum Fault {
    /// The band said no to the prompt, or is still busy with what came before: the front lives.
    Refused(String),
    /// The band was seeded too slowly to read chunk 0 by the deadline, or the main card had not
    /// copied a slot by then: neither is a fault of the band, and the front lives.
    Late(String),
    /// The front is dead.
    Dead(RuntimeError),
}

/// How the reader starts its answer to the open of a prompt that was let go before it opened: no
/// refusal of the band.
const LET_GO: &str = "it was let go";

/// Date the reply on the reader. A call may start before its first poll by most of its deadline.
#[derive(Clone)]
struct Replies(Sender<(Instant, FromReader)>);

impl Replies {
    fn send(&self, answer: FromReader) -> std::result::Result<(), ()> {
        self.0.send((Instant::now(), answer)).map_err(|_| ())
    }
}

/// The side of the front on its own thread. A builder gets it, builds the band on that thread,
/// and gives the band to [`Reader::serve`], or its error to [`Reader::fail`].
///
/// A builder must serve the reader on the thread the front joins.
/// ```compile_fail
/// use rllm_runtime::model::Reader;
/// fn move_reader(reader: Reader) {
///     std::thread::spawn(move || reader.fail("on another thread"));
/// }
/// ```
pub struct Reader {
    on_this_thread: std::marker::PhantomData<Rc<()>>,
    orders: Receiver<ToReader>,
    answers: Replies,
    /// Orders of prompts with a tag up to this one are not read.
    let_go: Arc<AtomicU64>,
    /// The cell "busy since", shared with the engine thread: nanoseconds after `epoch` plus one
    /// since the reader took the message it works on, 0 while it waits for one.
    busy: Arc<AtomicU64>,
    epoch: Instant,
    /// What a test has the reader wait for when it is told to stop ([`Poke::LateStop`]).
    #[cfg(any(test, feature = "testing"))]
    late_stop: Arc<Mutex<Option<Receiver<()>>>>,
}

/// When the reader of `busy` took the message it works on, if it works on one.
fn busy_since(busy: &AtomicU64, epoch: Instant) -> Option<Instant> {
    match busy.load(Ordering::Acquire) {
        0 => None,
        at => Some(epoch + Duration::from_nanos(at - 1)),
    }
}

/// A prompt open on the reader.
struct OpenPrompt {
    tag: u64,
    session: Session,
    skip: Skip,
    hooks: ReaderHooks,
}

impl Reader {
    /// Says the band is ready, then reads what the engine thread orders until it says stop or goes.
    pub fn serve(self, band: &mut Model<'_>) {
        let info = band.band_info().map_err(|e| e.to_string());
        let own = info.as_ref().map(|info| info.hand_over.clone()).ok();
        if self.answers.send(FromReader::Ready(info)).is_err() {
            return;
        }
        let Some(own) = own else {
            return;
        };
        let gone = |tag: u64| tag <= self.let_go.load(Ordering::Acquire);
        let pages = |band: &Model<'_>| band.kv_pages()[0];
        let mut prompt: Option<OpenPrompt> = None;
        let mut buffers: Option<SeedBuffers> = None;
        while let Ok(message) = self.orders.recv() {
            if !matches!(message, ToReader::Stop) {
                let at = self.epoch.elapsed().as_nanos() as u64 + 1;
                self.busy.store(at, Ordering::Release);
            }
            let answer = match message {
                ToReader::Stop => {
                    #[cfg(any(test, feature = "testing"))]
                    {
                        let late = self.late_stop.lock().map(|mut l| l.take());
                        if let Ok(Some(late)) = late {
                            let _ = late.recv();
                        }
                    }
                    return;
                }
                ToReader::Release(tag) => {
                    if let Some(mut open) = prompt.take_if(|open| open.tag <= tag) {
                        open.hooks.hold_release();
                    }
                    FromReader::Released { pages: pages(band) }
                }
                ToReader::Open {
                    tag,
                    tokens,
                    sizes,
                    skip,
                    hooks,
                    seed,
                } => {
                    // The band has room for one session.
                    prompt = None;
                    let session = if gone(tag) {
                        Err(LET_GO.into())
                    } else if let Some(error) = hooks.refuses() {
                        Err(error)
                    } else if sizes != own {
                        Err(differ(&own, &sizes))
                    } else {
                        band.session(tokens).map_err(|e| e.to_string())
                    };
                    let session = match (session, seed) {
                        (Ok(mut session), Some(seed)) => {
                            let left = || gone(tag);
                            #[cfg(any(test, feature = "testing"))]
                            let started = Instant::now();
                            match band.seed(&mut session, &seed, &hooks, &mut buffers, &left) {
                                Ok(true) => Ok(session),
                                Ok(false) => {
                                    #[cfg(any(test, feature = "testing"))]
                                    if let Some(slow) = &hooks.slow_seed {
                                        eprintln!(
                                            "front poke: the seed was left after {} ms",
                                            started.elapsed().as_millis()
                                        );
                                        if let Some(left) = &slow.left {
                                            let _ = left.send(());
                                        }
                                    }
                                    Err(format!("{LET_GO} while the band was seeded"))
                                }
                                Err(e) => Err(format!("the band could not be seeded: {e}")),
                            }
                        }
                        (session, _) => session,
                    };
                    match session {
                        Ok(session) => {
                            prompt = Some(OpenPrompt {
                                tag,
                                session,
                                skip,
                                hooks,
                            });
                            FromReader::Opened {
                                tag,
                                pages: pages(band),
                                peak: band.peak_bytes(),
                            }
                        }
                        Err(error) => FromReader::Failed {
                            tag,
                            chunk: None,
                            error,
                            pages: pages(band),
                        },
                    }
                }
                ToReader::Read(order) => {
                    let ours = |open: &OpenPrompt| open.tag == order.tag;
                    if gone(order.tag) || !prompt.as_ref().is_some_and(ours) {
                        prompt.take_if(|open| ours(open));
                        FromReader::Skipped { pages: pages(band) }
                    } else {
                        let open = prompt.as_mut().expect("our prompt");
                        let read = {
                            if open.hooks.hangs() {
                                return;
                            }
                            open.hooks.delay_chunk();
                            match open.hooks.fails(order.chunk) {
                                Some(error) => Err(error),
                                None => band
                                    .read_band_chunk(&mut open.session, &order, open.skip)
                                    .map_err(|e| e.to_string()),
                            }
                        };
                        if read.is_err() {
                            prompt = None;
                        }
                        match read {
                            Ok((bytes, probe)) => FromReader::Done {
                                tag: order.tag,
                                chunk: order.chunk,
                                bytes,
                                probe,
                                peak: band.peak_bytes(),
                                pages: pages(band),
                                late: gone(order.tag),
                            },
                            Err(error) => FromReader::Failed {
                                tag: order.tag,
                                chunk: Some(order.chunk),
                                error,
                                pages: pages(band),
                            },
                        }
                    }
                }
            };
            #[cfg(test)]
            let reply =
                prompt
                    .as_ref()
                    .and_then(|p| p.hooks.reply.as_ref())
                    .filter(|r| match answer {
                        FromReader::Opened { .. } => r.chunk.is_none(),
                        FromReader::Done { chunk, .. } => r.chunk == Some(chunk),
                        _ => false,
                    });
            #[cfg(test)]
            if let Some(reply) = reply.filter(|r| r.chunk.is_some()) {
                reply.before();
            }
            let sent = self.answers.send(answer);
            #[cfg(test)]
            if sent.is_ok()
                && let Some(reply) = reply.filter(|r| r.hold.is_none())
            {
                let _ = reply.reached.send(());
            }
            self.busy.store(0, Ordering::Release);
            if sent.is_err() {
                return;
            }
        }
    }

    /// Says the band could not be built.
    pub fn fail(self, error: impl fmt::Display) {
        let _ = self.answers.send(FromReader::Ready(Err(error.to_string())));
    }
}

/// A slot of rule 1, and the event behind the last copy out of it on the main stream.
struct Slot {
    /// None once it was left to a reader that did not stop.
    host: Option<MappedPinnedBuffer>,
    copied: CuEvent,
    /// A copy out of it was queued and not waited for.
    queued: bool,
}

/// Bytes of page-locked memory that the slots of every front of the process hold now: allocated
/// and not freed. A slot left behind with a reader that did not stop counts on.
static SLOT_BYTES: AtomicU64 = AtomicU64::new(0);

/// See [`SLOT_BYTES`]: what a test compares before a front is attached and after it stopped.
#[cfg(test)]
pub(super) fn slot_bytes() -> u64 {
    SLOT_BYTES.load(Ordering::Acquire)
}

impl Slot {
    fn new(host: MappedPinnedBuffer, copied: CuEvent) -> Self {
        SLOT_BYTES.fetch_add(host.len_bytes() as u64, Ordering::AcqRel);
        Self {
            host: Some(host),
            copied,
            queued: false,
        }
    }
    /// Leaves the memory to a reader that may still write into it, or a copy that may still read
    /// it: it is never freed.
    fn leave(&mut self) {
        std::mem::forget(self.host.take());
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(host) = self.host.take() {
            SLOT_BYTES.fetch_sub(host.len_bytes() as u64, Ordering::AcqRel);
        }
    }
}

/// A prompt on its way through the front.
struct Prompt {
    /// Of its session.
    serial: u64,
    tag: u64,
    /// Tokens of the session before its first chunk.
    start: usize,
    /// Its tokens from `start` on, and the chunks they make.
    tokens: usize,
    chunks: usize,
    /// The chunk to read next, counted from `start`.
    next: usize,
    /// Orders sent: chunks `0..sent`.
    sent: usize,
    /// The tokens of the orders sent and not read yet, from `next` on, and what they carried of
    /// the images.
    ordered: VecDeque<(Vec<u32>, Option<Arc<ChunkImages>>)>,
    /// Those of its session, kept for the orders: shared, not copied.
    images: Vec<PromptImage>,
    skip: Skip,
    probe: bool,
    /// The band takes `start` tokens from the kept prefixes first.
    seeded: bool,
    /// The band said it holds the prompt.
    opened: bool,
    /// It is in [`FrontCounters::prompts`].
    counted: bool,
}

/// What a waiting engine thread heard instead of an answer.
enum Silence {
    Timeout,
    Gone,
}

/// The engine thread's side of the front. Attach it with [`Model::attach_front`].
pub struct Front {
    band: BandInfo,
    orders: Sender<ToReader>,
    answers: Receiver<(Instant, FromReader)>,
    thread: Option<JoinHandle<()>>,
    timeout: Duration,
    /// Empty until attached.
    slots: Vec<Slot>,
    stream: Option<Arc<CudaStream>>,
    tag: u64,
    prompt: Option<Prompt>,
    /// Messages without an answer yet.
    outstanding: usize,
    /// Answers that came before they were waited for.
    early: Vec<Done>,
    dead: Option<String>,
    on: bool,
    peak: [usize; 3],
    /// Shared with the reader, see [`Reader::let_go`].
    let_go: Arc<AtomicU64>,
    /// KV pages that the band had mapped at its last answer.
    pages: usize,
    /// Chunks that the reader read to their end after their prompt was let go.
    late: usize,
    counters: FrontCounters,
    /// Why the band last refused a prompt, or was late with one.
    refusal: Option<String>,
    budget: Option<BandBudget>,
    /// The deadline of every wait of one call of [`Model::read`], all together (rule 4): set by
    /// [`Front::begin`].
    until: Instant,
    /// A wait of that call ran into it.
    ran_out: bool,
    /// During the call the reader answered work that came before (a
    /// chunk, or the open of an earlier prompt): a wait of the call that runs out is late, not
    /// dead. Only a reader silent for a whole deadline is dead, so answers that were there before
    /// the call, and releases, do not count.
    heard: bool,
    /// A reader busy longer than this with no prompt waiting for it hangs.
    hang: Duration,
    /// When the last prompt on the band stopped waiting for it.
    released_at: Instant,
    /// See [`Reader::busy`].
    busy: Arc<AtomicU64>,
    epoch: Instant,
    /// It died because its reader hung.
    hung: bool,
    /// It was warmed up and served: its death counts in [`FrontCounters::deaths`].
    warmed: bool,
    #[cfg(any(test, feature = "testing"))]
    poke: Option<Poke>,
    #[cfg(any(test, feature = "testing"))]
    seed_left: Option<Sender<()>>,
    #[cfg(any(test, feature = "testing"))]
    late_stop: Arc<Mutex<Option<Receiver<()>>>>,
}

/// A front whose band is being built on its own thread: what [`Front::spawn`] waits for, and what
/// a try to bring a dead front back polls without waiting.
pub(super) struct Opening {
    orders: Sender<ToReader>,
    answers: Receiver<(Instant, FromReader)>,
    thread: JoinHandle<()>,
    let_go: Arc<AtomicU64>,
    busy: Arc<AtomicU64>,
    epoch: Instant,
    timeout: Duration,
    budget: Option<BandBudget>,
    #[cfg(any(test, feature = "testing"))]
    late_stop: Arc<Mutex<Option<Receiver<()>>>>,
}

/// What [`Opening::poll`] found.
pub(super) enum Opened {
    Pending(Opening),
    /// The front, or why not with its thread, which may not have ended yet.
    Ready(std::result::Result<Box<Front>, NotReady>),
}

/// Why a band is no front, with its thread, which may not have ended yet.
pub(super) type NotReady = Box<(RuntimeError, Stopping)>;

impl Opening {
    /// The front once its band said it is ready, waiting for it at most `ready_within`. A band
    /// that failed is waited for until it ended, at most the deadline.
    pub(super) fn wait(self, ready_within: Duration) -> Result<Front> {
        let timeout = self.timeout;
        let ready = match self
            .answers
            .recv_timeout(ready_within)
            .map(|(_, answer)| answer)
        {
            Err(RecvTimeoutError::Timeout) => {
                return Err(RuntimeError::Invalid(format!(
                    "the front is not ready: no word within {} ms",
                    ready_within.as_millis()
                )));
            }
            answer => self.ready(answer),
        };
        ready.map_err(|not| {
            let (error, mut stopping) = *not;
            // It ends after it said so.
            let deadline = Instant::now() + timeout;
            while !stopping.poll() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            error
        })
    }

    /// The front once its band said it is ready, without waiting: also not for the thread of a band
    /// that failed, which comes back to be asked until it ended.
    pub(super) fn poll(self) -> Opened {
        match self.answers.try_recv() {
            Err(TryRecvError::Empty) => Opened::Pending(self),
            Ok((_, answer)) => Opened::Ready(self.ready(Ok(answer)).map(Box::new)),
            Err(TryRecvError::Disconnected) => Opened::Ready(
                self.ready(Err(RecvTimeoutError::Disconnected))
                    .map(Box::new),
            ),
        }
    }

    /// Tells the thread of the band to stop, and returns it without waiting: it ends once it
    /// reads that, or once the band is built and finds nobody to tell. It holds no slot.
    pub(super) fn stop(self) -> Stopping {
        let _ = self.orders.send(ToReader::Stop);
        Stopping::of(self.thread)
    }

    /// As [`Opening::stop`], and waits until the thread ended: for the thread of a try that
    /// nobody waits for any more, which ends only after it.
    fn close(self) {
        let mut stopping = self.stop();
        while !stopping.poll() {
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The front, or why not, after the first answer of its reader. Without a front the thread
    /// is told to stop and comes back with the error, whatever it said.
    fn ready(
        self,
        answer: std::result::Result<FromReader, RecvTimeoutError>,
    ) -> std::result::Result<Front, NotReady> {
        let failed =
            |what: String| RuntimeError::Invalid(format!("the front is not ready: {what}"));
        let band = match answer {
            Ok(FromReader::Ready(Ok(band))) => band,
            Ok(FromReader::Ready(Err(e))) => return Err(Box::new((failed(e), self.stop()))),
            Ok(_) => {
                let what = "it answered before it was ready".into();
                return Err(Box::new((failed(what), self.stop())));
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(Box::new((failed("no word in time".into()), self.stop())));
            }
            Err(RecvTimeoutError::Disconnected) => {
                let what = "its thread ended without a word".into();
                return Err(Box::new((failed(what), self.stop())));
            }
        };
        let counters = FrontCounters {
            layers: band.layers,
            ..Default::default()
        };
        Ok(Front {
            band,
            orders: self.orders,
            answers: self.answers,
            thread: Some(self.thread),
            timeout: self.timeout,
            slots: Vec::new(),
            stream: None,
            tag: 0,
            prompt: None,
            outstanding: 0,
            early: Vec::new(),
            dead: None,
            on: true,
            peak: [0; 3],
            let_go: self.let_go,
            pages: 0,
            late: 0,
            counters,
            refusal: None,
            budget: self.budget,
            until: Instant::now(),
            ran_out: false,
            heard: false,
            hang: HANG,
            released_at: self.epoch,
            busy: self.busy,
            epoch: self.epoch,
            hung: false,
            warmed: false,
            #[cfg(any(test, feature = "testing"))]
            poke: None,
            #[cfg(any(test, feature = "testing"))]
            seed_left: None,
            #[cfg(any(test, feature = "testing"))]
            late_stop: self.late_stop,
        })
    }
}

/// A front that was told to stop, with what must outlive its reader: the thread, and the two slots
/// of rule 1, which only the thread of the main model may free. Ask [`Stopping::poll`] on that
/// thread until it says the reader ended.
pub struct Stopping {
    thread: Option<JoinHandle<()>>,
    slots: Vec<Slot>,
    /// The main stream was idle when it stopped: no copy reads a slot any more.
    idle: bool,
    since: Instant,
    layers: usize,
}

impl Stopping {
    /// Whether the reader has ended. Once it has, joins it and frees the slots, on the thread of
    /// the caller, which must be the one of the main model (rule 1).
    pub fn poll(&mut self) -> bool {
        if self.thread.as_ref().is_some_and(|t| !t.is_finished()) {
            return false;
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if !self.idle {
            // A copy may still read them.
            for slot in &mut self.slots {
                slot.leave();
            }
        }
        self.slots.clear();
        true
    }
    /// A thread of a try that holds no slot: it ends by itself.
    pub(super) fn of(thread: JoinHandle<()>) -> Self {
        Self {
            thread: Some(thread),
            slots: Vec::new(),
            idle: true,
            since: Instant::now(),
            layers: 0,
        }
    }
    /// When it was told to stop.
    pub fn since(&self) -> Instant {
        self.since
    }
    /// The layers of its band.
    pub fn layers(&self) -> usize {
        self.layers
    }
}

fn leave_slots(slots: &mut [Slot], layers: usize, elapsed: impl FnOnce() -> Duration) {
    for slot in &mut *slots {
        slot.leave();
    }
    // Even preparing the warning can panic. The reader owns the memory first.
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr(),
        "the front of layers 0..{layers} did not stop in {} ms: it is left behind with {} slots of page-locked memory",
        elapsed().as_millis(),
        slots.len()
    );
}

impl Drop for Stopping {
    /// A reader that has not ended is left behind with its slots, as [`Front`] leaves it.
    fn drop(&mut self) {
        if self.poll() {
            return;
        }
        leave_slots(&mut self.slots, self.layers, || self.since.elapsed());
    }
}

/// How [`Front::open_with`] opens a front.
#[derive(Debug, Clone, Copy)]
pub struct FrontOptions {
    /// The band: layers `0..layers`.
    pub layers: usize,
    /// The CUDA ordinal of its card.
    pub ordinal: usize,
    /// Tokens of its one session at most, prompt and answer together. The band holds one prompt
    /// at a time, whatever the number of sessions of the main model.
    pub positions: usize,
    /// Its KV format, and its pages: by default one session of `positions` tokens.
    pub kv: KvOptions,
    /// What its card keeps for other work.
    pub reserve_bytes: u64,
    /// The deadline of every wait for it. By default [`timeout_from_env`].
    pub timeout: Option<Duration>,
    /// How long to wait for it to load.
    pub ready_within: Duration,
}

impl FrontOptions {
    /// A band of `layers` layers on the card of `ordinal`, with the defaults for the rest: a
    /// session of [`DEFAULT_POSITIONS`] tokens, the default [`KvOptions`] (set its format to that of
    /// the main model), [`RESERVE_BYTES`], and 10 minutes to load.
    pub fn new(layers: usize, ordinal: usize) -> Self {
        Self {
            layers,
            ordinal,
            positions: DEFAULT_POSITIONS,
            kv: KvOptions::default(),
            reserve_bytes: RESERVE_BYTES,
            timeout: None,
            ready_within: Duration::from_secs(600),
        }
    }
}

/// The deadline of rule 4 from [`TIMEOUT_ENV`], or [`TIMEOUT`].
pub fn timeout_from_env() -> Result<Duration> {
    match std::env::var(TIMEOUT_ENV) {
        Err(_) => Ok(TIMEOUT),
        Ok(ms) => {
            ms.trim().parse().map(Duration::from_millis).map_err(|_| {
                RuntimeError::Invalid(format!("{TIMEOUT_ENV}={ms} is no number of ms"))
            })
        }
    }
}

/// How what a band hands over differs from what the main model expects (rule 6).
fn differ(band: &[(Piece, usize)], main: &[(Piece, usize)]) -> String {
    let total = |list: &[(Piece, usize)]| list.iter().map(|(_, bytes)| bytes).sum::<usize>();
    let first = band.iter().zip(main).find(|(a, b)| a != b);
    let first = match first {
        Some(((a, x), (b, y))) => format!("{a} of {x} bytes where it expects {b} of {y}"),
        None => "one list is longer".into(),
    };
    format!(
        "it hands over {} pieces of {} bytes, the main model expects {} of {}: {first}",
        band.len(),
        total(band),
        main.len(),
        total(main)
    )
}

/// Waits until `thread` ends, at most until `deadline`.
fn ended_by(thread: &JoinHandle<()>, deadline: Instant) -> bool {
    loop {
        if thread.is_finished() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

impl Front {
    /// The front of layers `0..k` of the checkpoint in `dir`, on the card with CUDA ordinal
    /// `ordinal`: its thread makes the primary context of that card and opens the band there with
    /// [`Model::open_front_on`]. Waits for it at most `ready_within`.
    pub fn open(
        dir: PathBuf,
        manifest_dir: PathBuf,
        k: usize,
        ordinal: usize,
        limits: Limits,
        options: KvOptions,
        ready_within: Duration,
    ) -> Result<Self> {
        check_band(k)?;
        let build = Self::builder(dir, manifest_dir, k, ordinal, limits, options);
        Self::spawn(build, ready_within)
    }

    /// What the thread of a front of layers `0..k` on the card of `ordinal` runs: it makes the
    /// primary context of that card and opens the band there with [`Model::open_front_on`].
    fn builder(
        dir: PathBuf,
        manifest_dir: PathBuf,
        k: usize,
        ordinal: usize,
        limits: Limits,
        options: KvOptions,
    ) -> impl FnOnce(Reader) + Send + 'static {
        move |reader: Reader| {
            let opened = CudaContext::new(ordinal)
                .map_err(RuntimeError::from)
                .and_then(|ctx| Model::open_front_on(ctx, &dir, &manifest_dir, k, limits, options));
            match opened {
                Ok(mut band) => reader.serve(&mut band),
                Err(e) => reader.fail(e),
            }
        }
    }

    /// The front of `options`, for one session of up to `options.positions` tokens. Before anything
    /// is loaded it refuses a band whose expected peak ([`BandBudget`]) runs past the card less
    /// `options.reserve_bytes`. [`Front::budget`] says what it expected.
    pub fn open_with(dir: PathBuf, manifest_dir: PathBuf, options: FrontOptions) -> Result<Self> {
        Self::opening_with(dir, manifest_dir, options)?.wait(options.ready_within)
    }

    /// As [`Front::open_with`], and returns once the thread of the band started.
    pub(super) fn opening_with(
        dir: PathBuf,
        manifest_dir: PathBuf,
        options: FrontOptions,
    ) -> Result<Opening> {
        let FrontOptions {
            layers,
            ordinal,
            positions,
            kv,
            reserve_bytes,
            timeout,
            ready_within: _,
        } = options;
        check_band(layers)?;
        let budget = Self::band_budget(&dir, layers, positions, kv.format)?;
        let cards = rllm_cuda::list_cards().map_err(|e| RuntimeError::Invalid(e.to_string()))?;
        let card = cards.iter().find(|c| c.ordinal == ordinal).ok_or_else(|| {
            RuntimeError::Invalid(format!("no card has the CUDA ordinal {ordinal}"))
        })?;
        budget.check(card.total_bytes, reserve_bytes)?;
        let limits = limits_for(1, positions);
        let build = Self::builder(dir, manifest_dir, layers, ordinal, limits, kv);
        let timeout = match timeout {
            Some(timeout) => timeout,
            None => timeout_from_env()?,
        };
        let mut opening = Self::opening(build, timeout)?;
        opening.budget = Some(budget);
        Ok(opening)
    }

    /// What a band of layers `0..k` of the checkpoint in `dir` is expected to take at its peak,
    /// for one session of up to `positions` tokens in `format`. Reads the headers of the files
    /// only.
    pub fn band_budget(
        dir: &Path,
        k: usize,
        positions: usize,
        format: &KvFormat,
    ) -> Result<BandBudget> {
        let (_, manifest) = Manifest::read(dir, Identity::default())?;
        BandBudget::of(&manifest, k, positions, format)
    }

    /// What [`Front::open_with`] expected the band to take. None for a front opened otherwise.
    pub fn budget(&self) -> Option<&BandBudget> {
        self.budget.as_ref()
    }

    /// A front whose band `build` makes on the thread of the front, then gives to
    /// [`Reader::serve`]. Waits until it is ready, at most `ready_within`.
    pub fn spawn(
        build: impl FnOnce(Reader) + Send + 'static,
        ready_within: Duration,
    ) -> Result<Self> {
        Self::opening(build, timeout_from_env()?)?.wait(ready_within)
    }

    /// Starts the thread of a front whose band `build` makes, and returns at once.
    pub(super) fn opening(
        build: impl FnOnce(Reader) + Send + 'static,
        timeout: Duration,
    ) -> Result<Opening> {
        let (orders, todo) = mpsc::channel();
        let (answer, answers) = mpsc::channel();
        let let_go = Arc::new(AtomicU64::new(0));
        let busy = Arc::new(AtomicU64::new(0));
        let epoch = Instant::now();
        #[cfg(any(test, feature = "testing"))]
        let late_stop = Arc::new(Mutex::new(None));
        let reader_go = let_go.clone();
        let reader_busy = busy.clone();
        #[cfg(any(test, feature = "testing"))]
        let reader_stop = late_stop.clone();
        let thread = std::thread::Builder::new()
            .name("rllm-front".into())
            .spawn(move || {
                build(Reader {
                    on_this_thread: std::marker::PhantomData,
                    orders: todo,
                    answers: Replies(answer),
                    let_go: reader_go,
                    busy: reader_busy,
                    epoch,
                    #[cfg(any(test, feature = "testing"))]
                    late_stop: reader_stop,
                })
            })?;
        Ok(Opening {
            orders,
            answers,
            thread,
            let_go,
            busy,
            epoch,
            timeout,
            budget: None,
            #[cfg(any(test, feature = "testing"))]
            late_stop,
        })
    }

    /// Tells the reader to stop and returns at once, with what must outlive it. Waits only for the
    /// main stream, as rule 7 does. Unlike a drop, nothing is left behind here: [`Stopping::poll`]
    /// frees the slots once the reader ended.
    pub fn stop(mut self) -> Stopping {
        // Rule 7: no copy may read a slot when it goes.
        let idle = self.stream.take().is_none_or(|s| s.synchronize().is_ok());
        let _ = self.orders.send(ToReader::Stop);
        Stopping {
            thread: self.thread.take(),
            slots: std::mem::take(&mut self.slots),
            idle,
            since: Instant::now(),
            layers: self.band.layers,
        }
    }
    #[cfg(test)]
    pub(super) fn busy_since(&self) -> Option<Instant> {
        busy_since(&self.busy, self.epoch)
    }

    /// The hang, `--front-hang-ms` of the server ([`HANG`] by default).
    pub fn hang(&self) -> Duration {
        self.hang
    }
    pub fn set_hang(&mut self, hang: Duration) {
        self.hang = hang;
    }

    /// The layers of the band: `0..layers()`.
    pub fn layers(&self) -> usize {
        self.band.layers
    }
    /// What the band reported when it was ready.
    pub fn band(&self) -> &BandInfo {
        &self.band
    }
    /// High-water marks of the band, as [`Model::peak_bytes`] gives them, as of its last answer.
    pub fn band_peak_bytes(&self) -> [usize; 3] {
        self.peak
    }
    /// KV pages that the band had mapped at its last answer. A band that let its prompt go has
    /// none.
    pub fn band_kv_pages(&self) -> usize {
        self.pages
    }
    /// Chunks that the band read to their end after their prompt was let go. A chunk that it is
    /// reading when it hears of it ends, no other starts.
    pub fn late_chunks(&self) -> usize {
        self.late
    }
    /// Why the band last refused a prompt, or was late with one. The front lives on after either.
    pub fn last_refusal(&self) -> Option<&str> {
        self.refusal.as_deref()
    }
    /// Why the front is dead, if it is. A dead front reads nothing more.
    pub fn error(&self) -> Option<&str> {
        self.dead.as_deref()
    }
    /// Whether prompts may go through it: alive and on.
    pub fn live(&self) -> bool {
        self.dead.is_none() && self.on
    }
    /// Turns piping off and on without letting the front go. Off, every prompt reads on one card.
    pub fn set_on(&mut self, on: bool) {
        self.on = on;
    }
    /// The deadline of every wait of the engine thread for the front.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }
    pub fn set_timeout(&mut self, timeout: Duration) {
        self.timeout = timeout;
    }
    /// What it did so far.
    pub fn counters(&self) -> FrontCounters {
        let weights: u64 = self.band.weight_bytes.iter().map(|(_, _, b)| b).sum();
        let peak: usize = self.peak.iter().sum();
        FrontCounters {
            up: self.live(),
            band_peak_bytes: weights + peak as u64,
            band_kv_pages: self.pages,
            ..self.counters.clone()
        }
    }
    /// Waits until the reader has answered all it was sent, at most until the deadline. Nothing
    /// has to call it: the next prompt does it. While a prompt is on its way through the front it
    /// does nothing: the reads of that prompt take the answers.
    pub fn settle(&mut self) -> Result<()> {
        if self.prompt.is_some() {
            return Ok(());
        }
        let deadline = Instant::now() + self.timeout;
        while self.outstanding > 0 {
            let (_, answer) = self
                .answer(deadline)
                .map_err(|_| self.fault("it did not answer all it was sent"))?;
            if let Err(error) = self.take_left(&answer) {
                return Err(self.kill(error));
            }
        }
        Ok(())
    }

    /// The prompt already has its label. A real read error still ends the front.
    fn take_left(&mut self, answer: &FromReader) -> Result<()> {
        self.take(answer);
        if let FromReader::Failed {
            chunk: Some(chunk),
            error,
            ..
        } = answer
        {
            return Err(self.fault(format!("the reader failed chunk {chunk}: {error}")));
        }
        Ok(())
    }

    /// No prompt is waiting for these replies. Never wait for a release in an idle turn.
    fn tend(&mut self, now: Instant) {
        if self.prompt.is_none() && self.dead.is_none() {
            while self.outstanding > 0 {
                match self.answers.try_recv() {
                    Ok((_, answer)) => {
                        if let Err(error) = self.take_left(&answer) {
                            self.kill(error);
                            break;
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.kill(self.fault("its thread is gone"));
                        break;
                    }
                }
            }
        }
        self.check_hang(now);
    }

    /// What the next prompt leaves out or breaks, for tests. Off with None.
    #[cfg(any(test, feature = "testing"))]
    pub fn poke(&mut self, poke: Option<Poke>) {
        match poke {
            Some(Poke::SeedLeft(left)) => self.seed_left = Some(left),
            Some(Poke::LateStop(late)) => {
                if let Ok(mut stop) = self.late_stop.lock() {
                    *stop = Some(late);
                }
            }
            poke => self.poke = poke,
        }
    }

    fn fault(&self, what: impl fmt::Display) -> RuntimeError {
        RuntimeError::Invalid(format!(
            "the front of layers 0..{}: {what}",
            self.band.layers
        ))
    }

    /// Ends the front for good after `error`, which goes back to the caller.
    pub(super) fn kill(&mut self, error: RuntimeError) -> RuntimeError {
        if self.dead.is_none() {
            self.dead = Some(error.to_string());
            eprintln!("{error}: every prompt reads on one card from now on");
        }
        self.let_go_prompt(false);
        error
    }

    /// Lets the open prompt go: the reader reads none of its orders any more. With `release` it
    /// is also told at once, so that it lets the session of the prompt go even when it has no
    /// order left to read.
    fn let_go_prompt(&mut self, release: bool) {
        let Some(prompt) = self.prompt.take() else {
            return;
        };
        // A later prompt that cannot drain this one must not restart the clock.
        self.released_at = Instant::now();
        self.let_go.fetch_max(prompt.tag, Ordering::AcqRel);
        if release && self.dead.is_none() {
            match self.send(ToReader::Release(prompt.tag)) {
                Ok(()) => self.outstanding += 1,
                Err(e) => {
                    self.kill(e);
                }
            }
        }
    }

    /// The open prompt counts in [`FrontCounters::prompts`], once: what became of it is known,
    /// and it was not a refusal.
    fn count_prompt(&mut self) {
        if let Some(prompt) = self.prompt.as_mut().filter(|p| !p.counted) {
            prompt.counted = true;
            self.counters.prompts += 1;
        }
    }

    /// The session `serial` goes: if its prompt is on its way through the front, the reader lets it
    /// go. It counts now, by what this thread heard before: as a prompt once the band said "opened"
    /// here, else as `cancelled`, whatever the reader answers after or has answered unheard.
    pub(super) fn cancel(&mut self, serial: u64) {
        let Some(prompt) = self.prompt.as_mut().filter(|p| p.serial == serial) else {
            return;
        };
        if !prompt.opened && !prompt.counted {
            prompt.counted = true;
            let tokens = prompt.tokens;
            self.counters.pass_by(PassedBy::Cancelled, tokens);
        }
        self.count_prompt();
        self.let_go_prompt(true);
    }

    /// The front goes from its model: a prompt on its way counts now, as a prompt if the band said
    /// "opened" to it here, else as `dead`. It never counts again.
    fn count_left(&mut self) {
        let Some(prompt) = self.prompt.as_mut().filter(|p| !p.counted) else {
            return;
        };
        prompt.counted = true;
        if prompt.opened {
            self.counters.prompts += 1;
        } else {
            let tokens = prompt.tokens;
            self.counters.pass_by(PassedBy::Dead, tokens);
        }
    }

    /// A reader busy for longer than [`Front::hang`] with no prompt waiting for it hangs: the front
    /// dies, and says so.
    fn check_hang(&mut self, now: Instant) {
        if self.dead.is_some() || self.prompt.is_some() {
            return;
        }
        let Some(since) = busy_since(&self.busy, self.epoch) else {
            return;
        };
        let busy = now.saturating_duration_since(since.max(self.released_at));
        if busy > self.hang {
            self.hung = true;
            let what = format!(
                "its reader was busy for {} ms with no prompt waiting for it: it hangs",
                busy.as_millis()
            );
            self.kill(self.fault(what));
        }
    }

    /// A prompt that opened on the front reads on one card from here, after `fault`.
    pub(super) fn fall_back(&mut self, fault: Fault) {
        let tokens = self.prompt.as_ref().map_or(0, |p| p.tokens);
        match fault {
            Fault::Refused(why) => {
                // Refused when it opened: it never went through the front.
                eprintln!(
                    "{}: it reads on one card",
                    self.fault(format!("a prompt of {tokens} tokens was refused: {why}"))
                );
                self.refusal = Some(why);
                self.counters.pass_by(PassedBy::Refused, tokens);
                self.let_go_prompt(false);
            }
            Fault::Late(why) => {
                eprintln!(
                    "{}: it reads on one card",
                    self.fault(format!("a prompt of {tokens} tokens: {why}"))
                );
                self.refusal = Some(why);
                self.count_prompt();
                self.counters.fell_back += 1;
                self.let_go_prompt(true);
            }
            Fault::Dead(error) => {
                self.count_prompt();
                self.counters.fell_back += 1;
                self.kill(error);
            }
        }
    }

    /// A prompt that could not open on the front reads on one card.
    fn pass_by(&mut self, fault: Fault, tokens: usize) {
        let why = match fault {
            Fault::Refused(why) | Fault::Late(why) => {
                eprintln!(
                    "{}: it reads on one card",
                    self.fault(format!("a prompt of {tokens} tokens did not open: {why}"))
                );
                self.refusal = Some(why);
                PassedBy::Refused
            }
            Fault::Dead(error) => {
                self.kill(error);
                PassedBy::Dead
            }
        };
        self.counters.pass_by(why, tokens);
    }

    /// Allocates the slots on the main context, the context of `stream`.
    fn attach(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        if self.stream.is_some() {
            return Err(self.fault("it is attached to a model already"));
        }
        let bytes: usize = self.band.hand_over.iter().map(|(_, bytes)| bytes).sum();
        let ctx = stream.context();
        for _ in 0..2 {
            let host = MappedPinnedBuffer::alloc_zeroed(ctx, bytes)?;
            self.slots.push(Slot::new(host, CuEvent::new(ctx)?));
        }
        self.stream = Some(stream.clone());
        Ok(())
    }

    /// Whether the chunk of `serial` after `past` tokens goes through the front.
    pub(super) fn carries(&self, serial: u64, past: usize) -> bool {
        let prompt = self.prompt.as_ref();
        prompt.is_some_and(|p| p.serial == serial && p.start + p.next * PREFILL_CHUNK == past)
    }

    /// The chunk of the open prompt that starts after `past` tokens of its session.
    fn chunk_at(&self, past: usize) -> usize {
        let start = self.prompt.as_ref().map_or(0, |p| p.start);
        (past - start) / PREFILL_CHUNK
    }

    /// Tokens that the band of the open prompt took from the kept prefixes, if it was seeded.
    fn seeded(&self) -> usize {
        let prompt = self.prompt.as_ref();
        prompt.filter(|p| p.seeded).map_or(0, |p| p.start)
    }

    fn skip(&self) -> Skip {
        self.prompt.as_ref().map(|p| p.skip).unwrap_or_default()
    }

    /// A call of [`Model::read`] starts: its waits for the front end by one deadline from now.
    pub(super) fn begin(&mut self) {
        self.until = Instant::now() + self.timeout;
        self.ran_out = false;
        self.heard = false;
    }

    /// A wait of this call of [`Model::read`] ran into its deadline: the call reads nothing more.
    pub(super) fn ran_out(&self) -> bool {
        self.ran_out
    }

    /// Rule 2: the copy out of `slot` is over, or false at the deadline of the call.
    fn copied(&mut self, slot: usize) -> Result<bool> {
        if !self.slots[slot].queued {
            return Ok(true);
        }
        if !self.slots[slot].copied.wait_until(self.until)? {
            self.ran_out = true;
            return Ok(false);
        }
        self.slots[slot].queued = false;
        Ok(true)
    }

    /// Opens a prompt of the session `serial` whose tokens from `start` on are `prompt`, after the
    /// answers of any prompt before it. The session of the band holds `start + prompt.len()`. The
    /// orders of its chunks carry their part of `images`, the images of the session.
    #[allow(clippy::too_many_arguments)]
    fn open_prompt(
        &mut self,
        serial: u64,
        prompt: &[u32],
        start: usize,
        sizes: Vec<(Piece, usize)>,
        probe: bool,
        seed: Option<Box<Seed>>,
        images: &[PromptImage],
    ) -> std::result::Result<(), Fault> {
        if let Some(why) = &self.dead {
            return Err(Fault::Dead(self.fault(format!("it is dead: {why}"))));
        }
        let chunks = prompt.len().div_ceil(PREFILL_CHUNK);
        if chunks < 3 {
            return Err(Fault::Refused(
                "a prompt of fewer than three chunks reads on one card".into(),
            ));
        }
        // What an earlier prompt left on its way, its session dropped without a close: the reader
        // skips it. One that the band has not said "opened" to yet counts once its answers are in:
        // a refusal of the band as refused, else as a prompt.
        let earlier = self.prompt.as_ref();
        let earlier = earlier.filter(|p| !p.counted && !p.opened);
        let earlier = earlier.map(|p| (p.tag, p.tokens));
        if earlier.is_none() {
            self.count_prompt();
        }
        self.let_go_prompt(false);
        let mut refused = None;
        let drained = self.drain(earlier.map(|(tag, _)| tag), &mut refused);
        if let Some((_, tokens)) = earlier {
            match refused {
                Some(why) => self.pass_by(Fault::Refused(why), tokens),
                None => self.counters.prompts += 1,
            }
        }
        drained?;
        self.early.clear();
        // Rule 2 across prompts: no copy of the one before may still read a slot.
        for slot in 0..2 {
            match self.copied(slot) {
                Ok(true) => {}
                Ok(false) => {
                    return Err(Fault::Refused(format!(
                        "the main card did not copy slot {slot} within {} ms",
                        self.timeout.as_millis()
                    )));
                }
                Err(e) => return Err(Fault::Dead(e)),
            }
        }
        self.tag += 1;
        let (skip, hooks) = self.hooks();
        let seeded = seed.is_some();
        let open = ToReader::Open {
            tag: self.tag,
            tokens: start + prompt.len(),
            sizes,
            skip,
            hooks,
            seed,
        };
        self.send(open).map_err(Fault::Dead)?;
        self.outstanding += 1;
        self.prompt = Some(Prompt {
            serial,
            tag: self.tag,
            start,
            tokens: prompt.len(),
            chunks,
            next: 0,
            sent: 0,
            ordered: VecDeque::new(),
            images: images.to_vec(),
            skip,
            probe,
            seeded,
            opened: false,
            counted: false,
        });
        let ordered = self
            .order(0, &prompt[..PREFILL_CHUNK])
            .and_then(|()| self.order(1, &prompt[PREFILL_CHUNK..2 * PREFILL_CHUNK]));
        ordered.map_err(Fault::Dead)
    }

    /// Takes the answers to all that the reader was sent, by the deadline of the call. `refused`
    /// gets the reason of a refusal of the open of the prompt `earlier`, unless it was let go.
    fn drain(
        &mut self,
        earlier: Option<u64>,
        refused: &mut Option<String>,
    ) -> std::result::Result<(), Fault> {
        let deadline = self.until;
        let began = deadline - self.timeout;
        while self.outstanding > 0 {
            let answer = self.answer(deadline);
            self.ran_out |= matches!(answer, Err(Silence::Timeout));
            match answer {
                Ok((at, answer)) => {
                    if let FromReader::Failed {
                        tag,
                        chunk: None,
                        error,
                        ..
                    } = &answer
                        && Some(*tag) == earlier
                        && !error.starts_with(LET_GO)
                    {
                        *refused = Some(error.clone());
                    }
                    // An answer already queued at the first poll can still be work of this call.
                    if at >= began && !matches!(answer, FromReader::Released { .. }) {
                        self.heard = true;
                    }
                    self.take_left(&answer).map_err(Fault::Dead)?;
                }
                // Busy with the prompts before, but moving.
                Err(Silence::Timeout) if self.heard => {
                    return Err(Fault::Refused(format!(
                        "it was still reading what came before after {} ms",
                        self.timeout.as_millis()
                    )));
                }
                Err(Silence::Timeout) => {
                    return Err(Fault::Dead(self.fault(format!(
                        "it answered nothing within {} ms",
                        self.timeout.as_millis()
                    ))));
                }
                Err(Silence::Gone) => return Err(Fault::Dead(self.fault("its thread is gone"))),
            }
        }
        Ok(())
    }

    /// What the poke of a test does to the prompt that opens.
    #[cfg(any(test, feature = "testing"))]
    fn hooks(&mut self) -> (Skip, ReaderHooks) {
        let mut skip = Skip::default();
        let mut hooks = ReaderHooks::default();
        let slow_seed = |delay, started| {
            Some(Box::new(SlowSeed {
                delay,
                started,
                left: self.seed_left.clone(),
            }))
        };
        match self.poke.take() {
            #[cfg(test)]
            Some(Poke::Reply {
                chunk,
                reached,
                hold,
            }) => {
                hooks.reply = Some(Reply {
                    chunk,
                    reached,
                    hold,
                });
            }
            Some(Poke::KvOf(layer)) => {
                skip.kv_of = Some(layer);
                self.poke = Some(Poke::KvOf(layer));
            }
            Some(Poke::LeaveOut(piece)) => {
                skip.piece = Some(piece);
                self.poke = Some(Poke::LeaveOut(piece));
            }
            Some(Poke::FailAt(chunk)) => {
                hooks.fail_at = Some(chunk);
                self.poke = Some(Poke::FailAt(chunk));
            }
            // Once: the reader keeps it.
            Some(Poke::NeverAnswer(release)) => hooks.hang = Some(release),
            Some(Poke::Refuse) => {
                hooks.refuse = true;
                self.poke = Some(Poke::Refuse);
            }
            Some(Poke::Seed {
                fill,
                leave_out,
                check,
            }) => {
                (hooks.seed_fill, hooks.seed_skip) = (fill, leave_out);
                hooks.seed_check = check;
                self.poke = Some(Poke::Seed {
                    fill,
                    leave_out,
                    check,
                });
            }
            Some(Poke::SlowSeed(delay)) => {
                hooks.slow_seed = slow_seed(delay, None);
                self.poke = Some(Poke::SlowSeed(delay));
            }
            Some(Poke::CancelSeed(delay, started)) => {
                hooks.slow_seed = slow_seed(delay, Some(started));
            }
            // Once.
            Some(Poke::SlowChunk(delay)) => hooks.chunk_delay = Some(delay),
            Some(Poke::BusyOnRelease(hold)) => hooks.release_hold = Some(hold),
            other => self.poke = other,
        }
        (skip, hooks)
    }
    #[cfg(not(any(test, feature = "testing")))]
    fn hooks(&mut self) -> (Skip, ReaderHooks) {
        Default::default()
    }

    fn send(&self, message: ToReader) -> Result<()> {
        self.orders
            .send(message)
            .map_err(|_| self.fault("its thread is gone"))
    }

    /// Sends the order of `chunk`, whose tokens are `tokens`.
    fn order(&mut self, chunk: usize, tokens: &[u32]) -> Result<()> {
        let prompt = self.prompt.as_mut().expect("a prompt is open");
        if chunk != prompt.sent || chunk >= prompt.chunks {
            return Err(RuntimeError::Invalid(format!(
                "the front cannot order chunk {chunk} after {} of {}",
                prompt.sent, prompt.chunks
            )));
        }
        let slot = self.slots[chunk % 2].host.as_ref().expect("held");
        let past = prompt.start + chunk * PREFILL_CHUNK;
        let images = ChunkImages::of(&prompt.images, past, tokens.len()).map(Arc::new);
        let order = Order {
            tag: prompt.tag,
            chunk,
            past,
            tokens: tokens.to_vec(),
            images: images.clone(),
            slot: slot.host_ptr() as usize,
            slot_bytes: slot.len_bytes(),
            probe: prompt.probe,
        };
        prompt.sent += 1;
        prompt.ordered.push_back((tokens.to_vec(), images));
        self.send(ToReader::Read(order))?;
        self.outstanding += 1;
        Ok(())
    }

    /// The next answer, by `deadline`.
    fn answer(&self, deadline: Instant) -> std::result::Result<(Instant, FromReader), Silence> {
        let left = deadline.saturating_duration_since(Instant::now());
        self.answers.recv_timeout(left).map_err(|e| match e {
            RecvTimeoutError::Timeout => Silence::Timeout,
            RecvTimeoutError::Disconnected => Silence::Gone,
        })
    }

    /// Books an answer: one message less on its way, and what it says of the band.
    fn take(&mut self, answer: &FromReader) {
        match *answer {
            FromReader::Ready(_) => return,
            FromReader::Opened { pages, peak, .. } => {
                self.pages = pages;
                self.peak = peak;
            }
            FromReader::Done {
                pages, peak, late, ..
            } => {
                self.pages = pages;
                self.peak = peak;
                self.late += usize::from(late);
            }
            FromReader::Skipped { pages }
            | FromReader::Failed { pages, .. }
            | FromReader::Released { pages } => {
                self.pages = pages;
            }
        }
        self.outstanding = self.outstanding.saturating_sub(1);
    }

    /// Waits for "chunk done" of the open prompt (rule 3).
    fn wait_for(&mut self, chunk: usize) -> std::result::Result<Done, Fault> {
        if let Some(i) = self.early.iter().position(|d| d.chunk == chunk) {
            return Ok(self.early.swap_remove(i));
        }
        let tag = self.prompt.as_ref().expect("a prompt is open").tag;
        loop {
            let (_, answer) = match self.answer(self.until) {
                Ok(answer) => answer,
                Err(Silence::Gone) => return Err(Fault::Dead(self.fault("its thread is gone"))),
                Err(Silence::Timeout) => {
                    self.ran_out = true;
                    let prompt = self.prompt.as_ref().expect("a prompt is open");
                    // The band reads chunk 0 of a seeded prompt only once it is seeded, so a slow
                    // seed shows here, also when it said "opened" just before the deadline. A band
                    // that hangs is still found dead: the next prompt that opens waits for its
                    // answers, and hears nothing.
                    if prompt.seeded && chunk == 0 {
                        let what = match prompt.opened {
                            false => "was not seeded with",
                            true => "did not read chunk 0 after it was seeded with",
                        };
                        return Err(Fault::Late(format!(
                            "the band {what} {} tokens within {} ms",
                            prompt.start,
                            self.timeout.as_millis()
                        )));
                    }
                    // Only a reader silent for a whole deadline is dead: one that answered for what
                    // came before in this call took part of the deadline with that, and is late
                    // with this chunk.
                    if self.heard {
                        return Err(Fault::Late(format!(
                            "the band read what came before, then did not read chunk {chunk} \
                             within the {} ms of the call",
                            self.timeout.as_millis()
                        )));
                    }
                    let what = format!(
                        "no answer for chunk {chunk} within {} ms",
                        self.timeout.as_millis()
                    );
                    return Err(Fault::Dead(self.fault(what)));
                }
            };
            self.take(&answer);
            match answer {
                FromReader::Opened { tag: of, .. } if of == tag => {
                    let prompt = self.prompt.as_mut().expect("a prompt is open");
                    prompt.opened = true;
                    if prompt.seeded {
                        self.counters.seeded_tokens += prompt.start as u64;
                    }
                    self.count_prompt();
                }
                FromReader::Done {
                    tag: of,
                    chunk: done,
                    bytes,
                    probe,
                    ..
                } if of == tag => {
                    let done = Done {
                        chunk: done,
                        bytes,
                        probe,
                    };
                    if done.chunk == chunk {
                        return Ok(done);
                    }
                    self.early.push(done);
                }
                FromReader::Failed {
                    tag: of,
                    chunk: None,
                    error,
                    ..
                } if of == tag => return Err(Fault::Refused(error)),
                FromReader::Failed {
                    tag: of,
                    chunk: Some(failed),
                    error,
                    ..
                } if of == tag => {
                    let what = format!("the reader failed chunk {failed}: {error}");
                    return Err(Fault::Dead(self.fault(what)));
                }
                _ => {}
            }
        }
    }

    /// Waits for chunk `chunk` of the open prompt and checks it is the first of `rest`. Also what
    /// its order carried of the images.
    fn receive(
        &mut self,
        chunk: usize,
        rest: &[u32],
    ) -> std::result::Result<(Done, Option<Arc<ChunkImages>>), Fault> {
        let done = self.wait_for(chunk)?;
        #[cfg(any(test, feature = "testing"))]
        if matches!(self.poke, Some(Poke::BreakRule2)) {
            let prompt = self.prompt.as_ref().expect("a prompt is open");
            let after = chunk + 2;
            if after < prompt.chunks && prompt.sent == after {
                let end = rest.len().min(3 * PREFILL_CHUNK);
                self.order(after, &rest[2 * PREFILL_CHUNK..end])
                    .map_err(Fault::Dead)?;
                let early = self.wait_for(after)?;
                self.early.push(early);
            }
        }
        let prompt = self.prompt.as_mut().expect("a prompt is open");
        let (tokens, images) = prompt.ordered.pop_front().unzip();
        let ordered = tokens.as_deref() == Some(&rest[..rest.len().min(PREFILL_CHUNK)]);
        let next = std::mem::replace(&mut prompt.next, chunk + 1);
        if next != chunk || !ordered {
            return Err(Fault::Dead(self.fault(format!(
                "chunk {chunk} is not the chunk that it was ordered to read"
            ))));
        }
        Ok((done, images.flatten()))
    }

    /// Queues the copies of a chunk out of its slot to `pieces` on `stream`, then the event of
    /// rule 2. The caller checked that they add up to what the reader handed over.
    ///
    /// Invariant: `stream` is the main stream of the model, the stream on which [`Model::save`]
    /// copies the state of the session down after the chunk before. The state of chunk `c` reaches
    /// the kept prefixes before the bytes of chunk `c + 1` land on it only because both copies go
    /// on this one stream in the order they were issued. Whoever moves these copies to another
    /// stream must make that stream wait for an event recorded after the copy of the state, and
    /// prove the bits on two real cards: one card that plays both (an RTX 4060 Ti) runs the copies
    /// of all streams in one queue and cannot show the fault.
    fn copy_up(
        &mut self,
        done: &Done,
        pieces: &[(Piece, u64, usize)],
        stream: &CudaStream,
    ) -> Result<()> {
        let index = done.chunk % 2;
        let host = self.slots[index].host.as_ref().expect("held");
        let from = host.host_ptr();
        #[cfg(any(test, feature = "testing"))]
        if matches!(self.poke, Some(Poke::HiddenRow)) && pieces[0].0 == Piece::Hidden {
            // SAFETY: the reader is done with the slot, and no copy reads it yet.
            unsafe { *from ^= 1 };
        }
        let mut at = 0;
        for &(_, address, bytes) in pieces {
            let part = from.wrapping_add(at).cast::<c_void>();
            memcpy_htod_async(address, part, bytes, stream)?;
            at += bytes;
        }
        let slot = &mut self.slots[index];
        slot.copied.record(stream)?;
        slot.queued = true;
        Ok(())
    }

    /// Whether `done` fits the slot and is what `pieces` take.
    fn fits(&self, done: &Done, pieces: &[(Piece, u64, usize)]) -> std::result::Result<(), Fault> {
        let total: usize = pieces.iter().map(|(_, _, bytes)| bytes).sum();
        let host = self.slots[done.chunk % 2].host.as_ref().expect("held");
        if total != done.bytes || total > host.len_bytes() {
            let handed = done.bytes;
            return Err(Fault::Dead(self.fault(format!(
                "chunk {} came as {handed} bytes, the main model takes {total}",
                done.chunk
            ))));
        }
        Ok(())
    }

    /// After the chunk after `past` tokens is queued, the order of the chunk two after it under
    /// rule 2. `rest` is the prompt from that chunk on.
    pub(super) fn order_next(
        &mut self,
        past: usize,
        rest: &[u32],
    ) -> std::result::Result<(), Fault> {
        let chunk = self.chunk_at(past);
        let prompt = self.prompt.as_ref().expect("a prompt is open");
        let after = chunk + 2;
        #[cfg(any(test, feature = "testing"))]
        if matches!(self.poke, Some(Poke::OrderFailsAfter(c)) if c == chunk) {
            let what = format!("the test failed the order after chunk {chunk}");
            return Err(Fault::Dead(self.fault(what)));
        }
        if after >= prompt.chunks || prompt.sent > after {
            return Ok(());
        }
        match self.copied(after % 2) {
            Ok(true) => {}
            // A wait for the main card's own copy, after the band answered: the band is not at
            // fault, and the call keeps its one deadline (rule 4). The rest of the prompt reads on
            // one card; the slot stays marked, so the next prompt waits for it when it opens.
            Ok(false) => {
                return Err(Fault::Late(format!(
                    "the main card did not copy slot {} within {} ms",
                    after % 2,
                    self.timeout.as_millis()
                )));
            }
            Err(e) => return Err(Fault::Dead(e)),
        }
        let end = rest.len().min(3 * PREFILL_CHUNK);
        self.order(after, &rest[2 * PREFILL_CHUNK..end])
            .map_err(Fault::Dead)
    }

    /// The prompt is read.
    pub(super) fn end_prompt(&mut self) {
        self.count_prompt();
        // The band lets the pages of the prompt go now, not when the next prompt opens: one
        // message, whose answer the next prompt takes when it opens.
        self.let_go_prompt(true);
    }
}

/// The error of a session whose prompt went through `front`, which no longer carries it.
pub(super) fn let_go(front: Option<&Front>) -> RuntimeError {
    let what = "this prompt went through it, and it no longer carries it: another prompt took \
                it, or it went. Read the prompt again in a new session";
    match front {
        Some(front) => front.fault(what),
        None => RuntimeError::Invalid(format!("the front: {what}")),
    }
}

impl Drop for Front {
    fn drop(&mut self) {
        // Rule 7: no copy may read a slot when it goes.
        let idle = self.stream.as_ref().is_none_or(|s| s.synchronize().is_ok());
        let _ = self.orders.send(ToReader::Stop);
        let deadline = Instant::now() + self.timeout;
        let ended = self.thread.as_ref().is_none_or(|t| ended_by(t, deadline));
        if ended && idle {
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            return;
        }
        // The reader may still write into the slots, or a copy still read them: they stay.
        leave_slots(&mut self.slots, self.band.layers, || self.timeout);
    }
}

/// What [`Model::tend_front`] keeps to bring a dead front back.
pub(super) struct FrontLife {
    revive: Revive,
    /// Fronts told to stop whose readers have not ended yet.
    stopping: Vec<Stopped>,
    attempt: Attempt,
    /// The deadline, hang and switch of the front that died: the next one takes them.
    settings: Option<Settings>,
    /// The death of the attached front went to the backoff.
    noticed: bool,
    /// The attached front is warming up, on and with the deadline `W`, and these are its deadline
    /// and switch after the warm-up.
    warming: Option<Settings>,
}

/// What a front that comes back takes from the one that died.
#[derive(Debug, Clone, Copy)]
struct Settings {
    timeout: Duration,
    hang: Duration,
    on: bool,
}

/// A front told to stop.
struct Stopped {
    stopping: Stopping,
    /// Its reader hangs: found busy with no prompt waiting, or not ended [`Front::hang`] after.
    hung: bool,
    /// Its death counts in [`FrontCounters::deaths`].
    counts: bool,
}

/// A try to bring a dead front back.
enum Attempt {
    None,
    /// A thread of its own asks whether the card has room, and starts loading the band.
    Asking {
        asked: Asked,
        since: Instant,
    },
    Loading {
        opening: Opening,
        since: Instant,
    },
    /// Loaded, and waiting for the prompts on their way to end.
    Loaded {
        front: Box<Front>,
        since: Instant,
    },
}

/// The question of a try to the card of the band: its answer, the opening of the band if the card
/// has room, and the thread that asks.
pub(super) struct Asked {
    answer: Receiver<Result<Opening>>,
    thread: Option<JoinHandle<()>>,
}

impl From<Receiver<Result<Opening>>> for Asked {
    /// An answer that no thread of the try gives, for tests.
    fn from(answer: Receiver<Result<Opening>>) -> Self {
        Self {
            answer,
            thread: None,
        }
    }
}

/// How long the card of the band may take to say what is free before the try fails: 300 times the
/// longest of 70 to 102 ms measured on an RTX 4060 Ti.
const ASK: Duration = Duration::from_secs(30);

/// What loads a band for [`Model::tend_front`] in tests: see [`Model::make_fronts_with`].
#[cfg(any(test, feature = "testing"))]
pub(super) type Maker = Arc<dyn Fn() -> Result<Opening> + Send + Sync>;

impl FrontLife {
    fn new(revive: Revive, settings: Option<Settings>) -> Self {
        Self {
            revive,
            stopping: Vec::new(),
            attempt: Attempt::None,
            settings,
            noticed: false,
            warming: None,
        }
    }

    /// What the front is doing while none is attached. `hung` from the turn of
    /// [`FrontLife::poll_stopping`] that counts the hang in [`FrontCounters::hangs`], so that the
    /// label and the counter change together. A thread of a try that failed (`counts` false) makes
    /// it `hung` with no hang counted: only the death of a front that was live counts.
    fn state(&self) -> FrontState {
        if self.stopping.iter().any(|s| s.hung) {
            FrontState::Hung
        } else if !matches!(self.attempt, Attempt::None) || self.warming.is_some() {
            FrontState::Reviving
        } else {
            FrontState::Dead
        }
    }

    fn hang(&self) -> Duration {
        self.settings.map_or(HANG, |s| s.hang)
    }

    /// A try is under way: a prompt that opens now counts as `reviving`.
    fn trying(&self) -> bool {
        !matches!(self.attempt, Attempt::None) || self.warming.is_some()
    }

    /// Frees what the readers that ended held, on the thread of the main model (rule 1). One that
    /// has not ended [`Front::hang`] after it was told to stop hangs.
    fn poll_stopping(&mut self, now: Instant, gone: &mut FrontCounters) {
        let hang = self.hang();
        self.stopping.retain_mut(|s| {
            if s.stopping.poll() {
                return false;
            }
            if !s.hung && now.saturating_duration_since(s.stopping.since()) > hang {
                s.hung = true;
                gone.hangs += u64::from(s.counts);
                eprintln!(
                    "the reader of the front of layers 0..{} did not stop in {} ms: it hangs, \
                     and no front comes back while it holds its card",
                    s.stopping.layers(),
                    hang.as_millis()
                );
            }
            true
        });
    }

    /// The try ends without a front.
    fn failed(&mut self, why: impl fmt::Display) {
        self.attempt = Attempt::None;
        eprintln!("the try to bring the front back failed: {why}");
    }

    /// A front of a try that failed stops at `now`, without waiting for its reader.
    fn stop(&mut self, front: Front, now: Instant) {
        let mut stopping = front.stop();
        stopping.since = stopping.since.max(now);
        self.stopping.push(Stopped {
            stopping,
            hung: false,
            counts: false,
        });
    }

    /// The thread of a try that failed, told to stop at `now`: no try starts until it ended.
    fn track(&mut self, mut stopping: Stopping, now: Instant) {
        stopping.since = stopping.since.max(now);
        stopping.layers = self.revive.options.layers;
        self.stopping.push(Stopped {
            stopping,
            hung: false,
            counts: false,
        });
    }

    /// The attached front is dead at `now`: the tries count from its first turn dead.
    fn died(&mut self, now: Instant) {
        if !self.noticed {
            self.noticed = true;
            self.revive.backoff.died(now);
        }
    }

    /// The dead front went at `now`: it stops without waiting for its reader. Its deadline, hang
    /// and switch go to the next one.
    fn went(&mut self, front: Front, now: Instant) {
        self.settings = Some(front.settings());
        let (hung, counts) = (front.hung, front.warmed);
        eprintln!(
            "the front of layers 0..{} goes: {}",
            front.layers(),
            front.error().unwrap_or_default()
        );
        let mut stopping = front.stop();
        stopping.since = stopping.since.max(now);
        self.stopping.push(Stopped {
            stopping,
            hung,
            counts,
        });
    }

    /// One turn of a try once nothing dead is attached, by the clock `now`: frees what the
    /// readers that ended held, then starts a try when one is due and no thread of an earlier one
    /// lives and no prompt is on its way (`between`), with `ask`; or takes the next step of the try
    /// under way. A band that loaded comes back, to be attached. What it counts goes to `gone`.
    fn turn(
        &mut self,
        now: Instant,
        attached: bool,
        between: bool,
        gone: &mut FrontCounters,
        ask: impl FnOnce(&Revive) -> std::result::Result<Asked, String>,
    ) -> Step {
        self.poll_stopping(now, gone);
        match std::mem::replace(&mut self.attempt, Attempt::None) {
            Attempt::None => {
                let due = !attached
                    && self.stopping.is_empty()
                    && self.revive.backoff.due(now)
                    && between;
                if due {
                    self.revive.backoff.tried(now);
                    gone.revive_tries += 1;
                    match ask(&self.revive) {
                        Ok(asked) => self.attempt = Attempt::Asking { asked, since: now },
                        Err(why) => self.failed(why),
                    }
                }
                Step::Idle
            }
            Attempt::Asking { asked, since } => {
                let Asked { answer, thread } = asked;
                match answer.try_recv() {
                    Err(TryRecvError::Empty) if now.saturating_duration_since(since) > ASK => {
                        // Its thread may be stuck in the driver: no try beside it, and `hung` once
                        // it outlives the hang. A band that it starts to load after this it stops
                        // itself, and ends after it.
                        self.failed(format!(
                            "the card did not say within {} s whether it has room",
                            ASK.as_secs()
                        ));
                    }
                    Err(TryRecvError::Empty) => {
                        let asked = Asked { answer, thread };
                        self.attempt = Attempt::Asking { asked, since };
                        return Step::Idle;
                    }
                    Ok(Ok(opening)) => {
                        self.attempt = Attempt::Loading {
                            opening,
                            since: now,
                        };
                    }
                    Ok(Err(error)) => self.failed(error),
                    Err(TryRecvError::Disconnected) => self.failed("its thread ended"),
                }
                // It ends once it answered, or once it stopped the band it started too late.
                if let Some(thread) = thread {
                    self.track(Stopping::of(thread), now);
                }
                Step::Idle
            }
            Attempt::Loading { opening, since } => match opening.poll() {
                Opened::Pending(opening) => {
                    let within = self.revive.options.ready_within;
                    if now.saturating_duration_since(since) > within {
                        self.failed(format!("the band did not load in {} s", within.as_secs()));
                        // Its thread may be stuck in the driver: no try beside it, and `hung` once
                        // it outlives the hang.
                        self.track(opening.stop(), now);
                    } else {
                        self.attempt = Attempt::Loading { opening, since };
                    }
                    Step::Idle
                }
                Opened::Ready(Ok(front)) => Step::Loaded { front, since: now },
                Opened::Ready(Err(not)) => {
                    let (error, stopping) = *not;
                    self.failed(error);
                    self.track(stopping, now);
                    Step::Idle
                }
            },
            Attempt::Loaded { front, since } => Step::Loaded { front, since },
        }
    }

    /// Where a band loaded since `since` goes at `now`: attached, with the deadline `W` and the
    /// hang and switch of the front that died, once no prompt is on its way (`between`) and the
    /// warm-up has room (`room`). While prompts are on their way it waits and no new prompt opens;
    /// between prompts without room it waits for a later turn and holds nothing back, since only a
    /// prompt that ends frees the room. Either way for [`HOLD`] at most: past it the try fails.
    fn place(
        &mut self,
        mut front: Box<Front>,
        since: Instant,
        now: Instant,
        between: bool,
        room: bool,
    ) -> Place {
        if now.saturating_duration_since(since) > self.revive.hold {
            self.failed(format!(
                "the loaded band waited more than {} s",
                self.revive.hold.as_secs()
            ));
            self.stop(*front, now);
            return Place::Wait;
        }
        if between && room {
            let settings = self.settings.unwrap_or(Settings {
                timeout: front.timeout,
                hang: front.hang,
                on: front.on,
            });
            front.timeout = settings.timeout.max(self.revive.warm_up);
            front.hang = settings.hang;
            // On for the warm-up whatever the switch of the one that died, so that the warm-up
            // reads through the band; the switch comes back after it.
            front.on = true;
            return Place::Attach(front, settings);
        }
        self.attempt = Attempt::Loaded { front, since };
        if between { Place::Wait } else { Place::Hold }
    }

    /// The warm-up of the attached front went well: nothing is dead any more, and the tries
    /// count from 1 again at the next death.
    fn revived(&mut self, gone: &mut FrontCounters) {
        self.noticed = false;
        self.revive.backoff.revived();
        gone.revives += 1;
    }
}

/// What one turn of a try leaves to the model.
enum Step {
    Idle,
    /// A band loaded since `since`: see [`FrontLife::place`].
    Loaded {
        front: Box<Front>,
        since: Instant,
    },
}

/// Where a loaded band goes this turn.
enum Place {
    /// Attach it, with the settings that it takes after its warm-up.
    Attach(Box<Front>, Settings),
    /// It waits, and no new prompt opens: [`FrontTurn::Hold`].
    Hold,
    /// Nothing waits on it: [`FrontTurn::Idle`].
    Wait,
}

fn ask_channel() -> (mpsc::SyncSender<Result<Opening>>, Receiver<Result<Opening>>) {
    // A successful send must have a receiver, even between the last poll and drop.
    mpsc::sync_channel(0)
}

/// What the thread of a try that asks the card says: the band that it started to load, or
/// why not. A try that gave up asking no longer hears it: then the band stops, and the thread ends
/// only once the band ended, so that no band loads beside the next try.
fn answer(tell: &mpsc::SyncSender<Result<Opening>>, asked: Result<Opening>) {
    if let Err(mpsc::SendError(Ok(opening))) = tell.send(asked) {
        opening.close();
    }
}

impl Front {
    fn settings(&self) -> Settings {
        Settings {
            timeout: self.timeout,
            hang: self.hang,
            on: self.on,
        }
    }
}

impl Model<'_> {
    /// Lets prompts read through `front` and drops the one attached before. A prompt goes through
    /// it only when all of these hold: the front is alive and on; the session is new; the prompt
    /// has more than two chunks, or after what it restores from the kept prefixes a rest of
    /// [`SEED_MIN_CHUNKS`] or more; nobody keeps the prompt off it ([`Session::set_pipe`],
    /// [`Session::set_between`]); the model reads on the resident path. Any other prompt reads on
    /// one card.
    ///
    /// Refuses a band that hands over other sizes than this model takes (rule 6): that holds for
    /// every prompt. It needs room for a session of one chunk to find that out.
    pub fn attach_front(&mut self, front: Front) -> Result<()> {
        self.attach(front).map_err(|(_, error)| error)
    }

    /// As [`Model::attach_front`], and gives the front back when it fails.
    fn attach(&mut self, mut front: Front) -> std::result::Result<(), (Box<Front>, RuntimeError)> {
        let layers = self.manifest.config.text_config.num_hidden_layers;
        if self.head.is_none() || self.accel.is_none() {
            let error =
                front.fault("only a whole model on the resident path reads through a front");
            return Err((Box::new(front), error));
        }
        if let Err(error) = self.checkpoint.check(&front.band.checkpoint) {
            return Err((Box::new(front), error));
        }
        if front.layers() >= layers {
            let error = front.fault(format!("the model has {layers} layers"));
            return Err((Box::new(front), error));
        }
        let sizes = match self.hand_over_sizes(front.layers()) {
            Ok(sizes) => sizes,
            Err(error) => return Err((Box::new(front), error)),
        };
        if sizes != front.band.hand_over {
            let error = front.fault(differ(&front.band.hand_over, &sizes));
            return Err((Box::new(front), error));
        }
        if let Err(error) = front.attach(&self.stream) {
            return Err((Box::new(front), error));
        }
        if let Some(old) = self.front.take() {
            drop(self.retire(old));
        }
        self.front_gone.get_or_insert_with(FrontCounters::default);
        self.front = Some(front);
        Ok(())
    }
    /// Lets the front go. Dropping it stops its thread (rule 7) and frees its slots, so it must be
    /// dropped on the thread of this model, which allocated them (rule 1). What it counted stays in
    /// [`Model::front_totals`], with a prompt on its way that was not counted yet.
    pub fn detach_front(&mut self) -> Option<Front> {
        let front = self.front.take()?;
        if let Some(life) = &mut self.front_life {
            life.warming = None;
        }
        Some(self.retire(front))
    }

    /// A front leaves the model: what it counted goes to the totals of the fronts that went, with
    /// its prompt on its way and its death.
    fn retire(&mut self, mut front: Front) -> Front {
        front.count_left();
        let gone = self.front_gone.get_or_insert_with(FrontCounters::default);
        gone.add(&front.counters);
        if front.dead.is_some() && front.warmed {
            gone.deaths += 1;
            gone.hangs += u64::from(front.hung);
        }
        front
    }
    pub fn front(&self) -> Option<&Front> {
        self.front.as_ref()
    }
    pub fn front_mut(&mut self) -> Option<&mut Front> {
        self.front.as_mut()
    }
    /// What the attached front did so far. None without one.
    pub fn front_counters(&self) -> Option<FrontCounters> {
        self.front.as_ref().map(Front::counters)
    }

    // What a server calls to bring a dead front back, and to say what it is doing.

    /// What every front of this model did, added up across the fronts that went, with the gauges of
    /// the one attached now. Without one, once one was: `up` false, `layers`, `band_peak_bytes` and
    /// `band_kv_pages` 0. None while none ever was. [`Model::front_counters`] stays the numbers of
    /// the front attached alone.
    pub fn front_totals(&self) -> Option<FrontCounters> {
        let gone = self.front_gone.as_ref()?;
        let mut total = match &self.front {
            Some(front) => {
                let mut now = front.counters();
                if front.dead.is_some() && front.warmed {
                    now.deaths += 1;
                    now.hangs += u64::from(front.hung);
                }
                now
            }
            None => FrontCounters::default(),
        };
        total.add(gone);
        if self.warming() {
            total.up = false;
        }
        Some(total)
    }

    pub(super) fn warming(&self) -> bool {
        self.front_life
            .as_ref()
            .is_some_and(|life| life.warming.is_some())
    }

    /// What the front is doing, once one was attached: `live`, `off`, `dead`, `hung` or
    /// `reviving`. None while none ever was: the server says why. Also None once the front went,
    /// if [`Model::keep_front_alive`] was never called: a server whose front failed when it
    /// started says `failed` then.
    pub fn front_state(&self) -> Option<FrontState> {
        if self.warming() {
            return Some(FrontState::Reviving);
        }
        if let Some(front) = &self.front {
            return Some(if front.dead.is_some() {
                match front.hung {
                    true => FrontState::Hung,
                    false => FrontState::Dead,
                }
            } else if !front.on {
                FrontState::Off
            } else {
                FrontState::Live
            });
        }
        Some(self.front_life.as_ref()?.state())
    }

    /// From now on [`Model::tend_front`] brings the attached front back after it dies, as
    /// `revive` says. Call it once the first front is attached and warmed up: from then on its
    /// death counts in [`FrontCounters::deaths`].
    pub fn keep_front_alive(&mut self, revive: Revive) {
        let settings = self.front.as_mut().map(|front| {
            front.warmed = true;
            front.settings()
        });
        self.front_gone.get_or_insert_with(FrontCounters::default);
        match &mut self.front_life {
            Some(life) => {
                life.revive = revive;
                life.settings = settings.or(life.settings);
            }
            None => self.front_life = Some(Box::new(FrontLife::new(revive, settings))),
        }
    }

    /// One turn of bringing a dead front back: finds a front that hangs, lets a dead front go once
    /// no prompt is on its way, frees the slots of readers that ended, loads a band in the
    /// background when a try is due, and attaches it. The engine thread calls it after every step,
    /// and every [`TEND`] while it has nothing to do. `now` is the clock.
    pub fn tend_front(&mut self, now: Instant) -> FrontTurn {
        if let Some(front) = &mut self.front {
            front.tend(now);
        }
        let Some(mut life) = self.front_life.take() else {
            return FrontTurn::Idle;
        };
        let turn = self.tend(&mut life, now);
        self.front_life = Some(life);
        turn
    }

    /// One turn of [`Model::tend_front`] once the model keeps its front alive: what the model
    /// does around [`FrontLife::turn`] and [`FrontLife::place`], which decide.
    fn tend(&mut self, life: &mut FrontLife, now: Instant) -> FrontTurn {
        if life.warming.is_some() {
            // The server may need several turns, with decode steps between chunks.
            return FrontTurn::WarmUp;
        }
        // A dead front goes once no prompt is on its way.
        if self.front.as_ref().is_some_and(|f| f.dead.is_some()) {
            life.died(now);
            if self.between_prompts() {
                let front = self.front.take().expect("dead");
                let front = self.retire(front);
                life.went(front, now);
            }
        }
        let (attached, between) = (self.front.is_some(), self.between_prompts());
        #[cfg(any(test, feature = "testing"))]
        let maker = self.front_maker.clone();
        let fail = &mut self.front_fail_next;
        let gone = self.front_gone.get_or_insert_with(FrontCounters::default);
        let step = life.turn(now, attached, between, gone, |revive| {
            if std::mem::take(fail) {
                return Err("the test failed the load of the band".into());
            }
            #[cfg(any(test, feature = "testing"))]
            return Self::ask(revive, maker);
            #[cfg(not(any(test, feature = "testing")))]
            Self::ask(revive)
        });
        let Step::Loaded { front, since } = step else {
            return FrontTurn::Idle;
        };
        let between = self.between_prompts();
        let room = between && self.room(WARM_UP_TOKENS).is_ok();
        match life.place(front, since, now, between, room) {
            Place::Hold => FrontTurn::Hold,
            Place::Wait => FrontTurn::Idle,
            Place::Attach(front, settings) => match self.attach(*front) {
                Ok(()) => {
                    life.warming = Some(settings);
                    FrontTurn::WarmUp
                }
                Err((front, error)) => {
                    life.failed(error);
                    life.stop(*front, now);
                    FrontTurn::Idle
                }
            },
        }
    }

    /// Asks a thread of its own whether the card of the band has room for it now, and if so to
    /// start loading the band. The thread comes back with the answer, to be kept until it ended.
    fn ask(
        revive: &Revive,
        #[cfg(any(test, feature = "testing"))] maker: Option<Maker>,
    ) -> std::result::Result<Asked, String> {
        let (tell, asked) = ask_channel();
        let (dir, manifest_dir, options) = (
            revive.dir.clone(),
            revive.manifest_dir.clone(),
            revive.options,
        );
        let ask = move || -> Result<Opening> {
            let kv = options.kv.format;
            let budget = Front::band_budget(&dir, options.layers, options.positions, kv)?;
            let card = rllm_cuda::device::card_memory_here(options.ordinal)
                .map_err(|e| RuntimeError::Invalid(e.to_string()))?;
            let (total, free) = (card.total_bytes, card.free_bytes);
            match budget.fit(total, free, options.reserve_bytes) {
                Fit::Fits { .. } => {}
                Fit::TooSmall => {
                    return Err(RuntimeError::Invalid(format!(
                        "card {} is too small for {budget}",
                        options.ordinal
                    )));
                }
                Fit::Busy { short } => {
                    return Err(RuntimeError::Invalid(format!(
                        "card {} lacks {} MiB for {budget}: others hold it",
                        options.ordinal,
                        short >> 20
                    )));
                }
            }
            #[cfg(any(test, feature = "testing"))]
            if let Some(maker) = maker {
                return maker();
            }
            Front::opening_with(dir, manifest_dir, options)
        };
        let thread = std::thread::Builder::new()
            .name("rllm-front-revive".into())
            .spawn(move || answer(&tell, ask()));
        let thread = thread.map_err(|e| format!("the try has no thread: {e}"))?;
        Ok(Asked {
            answer: asked,
            thread: Some(thread),
        })
    }

    /// How the warm-up after [`FrontTurn::WarmUp`] went. Ok: the front takes the deadline, the
    /// hang and the switch of the one that died, and is `live`. Err: it goes, and the try counts
    /// as one that failed.
    pub fn front_warmed(&mut self, now: Instant, warmed: std::result::Result<(), String>) {
        let Some(mut life) = self.front_life.take() else {
            return;
        };
        if let Some(settings) = life.warming.take() {
            match (warmed, self.front.take()) {
                (Ok(()), Some(mut front)) if front.dead.is_none() => {
                    front.timeout = settings.timeout;
                    front.on = settings.on;
                    front.warmed = true;
                    self.front = Some(front);
                    let gone = self.front_gone.get_or_insert_with(FrontCounters::default);
                    life.revived(gone);
                    eprintln!("the front is back");
                }
                (warmed, front) => {
                    let why = match (&warmed, &front) {
                        (Err(why), _) => why.clone(),
                        (Ok(()), Some(front)) => front.error().unwrap_or_default().to_owned(),
                        (Ok(()), None) => "it went".to_owned(),
                    };
                    life.failed(format!("the warm-up failed: {why}"));
                    if let Some(front) = front {
                        let front = self.retire(front);
                        life.stop(front, now);
                    }
                }
            }
        }
        self.front_life = Some(life);
    }

    /// No prompt is on its way. No prompt is read in part (staged, or restoring from the kept
    /// prefixes), and no prompt is open on the front. Only then may a front go, come or warm up. A
    /// prompt is on its way from its first call of [`Model::read`] until the call that draws after
    /// it, one that breaks its session, or [`Model::close`]; one that was open on the front when its
    /// session broke, until the close. What another prompt does that is read between two of
    /// its chunks changes nothing of that.
    pub fn between_prompts(&self) -> bool {
        let staged = self.accel.as_ref().is_some_and(|a| !a.staged.is_empty());
        let piped = self.front.as_ref().is_some_and(|f| f.prompt.is_some());
        !staged && !piped && self.on_the_way.is_empty()
    }

    /// Puts back the longest wait from before a warm-up, which no client sent: the server reads
    /// [`FrontCounters::wait_longest`] of [`Model::front_totals`] before it, and gives it here
    /// after it. The totals then say `longest`.
    pub fn set_front_wait_longest(&mut self, longest: Duration) {
        if let Some(gone) = &mut self.front_gone {
            gone.wait_longest = longest;
        }
        if let Some(front) = &mut self.front {
            front.counters.wait_longest = front.counters.wait_longest.min(longest);
        }
    }

    /// The next band that [`Model::tend_front`] loads fails to load, for tests.
    #[cfg(any(test, feature = "testing"))]
    pub fn fail_next_front_load(&mut self) {
        self.front_fail_next = true;
    }

    /// [`Model::tend_front`] loads its bands with `make` from now on, for tests whose band is not
    /// one that [`Front::open_with`] opens. The card is still asked whether it has room. Also for
    /// the tests of other crates, through [`crate::model::testing::Fixture::revive_with_bands`].
    #[cfg(any(test, feature = "testing"))]
    pub(super) fn make_fronts_with(&mut self, make: Maker) {
        self.front_maker = Some(make);
    }
    /// What the last prompt read through [`Model::read`] did: how many of its chunks went
    /// through the front, and while probing what they took. [`Session::read_report`] says it for
    /// each session.
    pub fn last_read(&self) -> &ReadReport {
        &self.report
    }

    /// The bytes of every piece that a full chunk of a band of `k` layers hands over to this model.
    fn hand_over_sizes(&self, k: usize) -> Result<Vec<(Piece, usize)>> {
        let session = self.bare_session(PREFILL_CHUNK)?;
        let sizes = self.hand_over(&session, 0, 0, PREFILL_CHUNK, k, Skip::default())?;
        Ok(sizes.into_iter().map(|(p, _, bytes)| (p, bytes)).collect())
    }

    /// Whether the prompt of `session`, of which `rest` tokens are left to read, goes through the
    /// front, and if not why. None for a prompt that no front could take: no front attached, or a
    /// session that cannot read.
    ///
    /// Kept prefixes do not stand in the way. Of a prompt that restores nothing, the session of the
    /// main model holds after every chunk the bytes that a read on one card leaves, and
    /// [`Model::save`] runs at the same place on both paths. The order of the main stream keeps the
    /// state that is saved after chunk `c` ahead of the bytes of chunk `c + 1` that the band hands
    /// over, because both go on that one stream: see [`Front::copy_up`].
    ///
    /// A prompt that `restores` from the kept prefixes is asked about at its first restore, with
    /// the tokens after the hit as `rest`: its band is seeded.
    fn pipe_or_why(
        &self,
        session: &Session,
        rest: usize,
        restoring: bool,
    ) -> std::result::Result<(), Option<PassedBy>> {
        // No front, and none to bring back: nothing counts, also after a front that did not warm up
        // let go at start-up (`failed`).
        if self.front.is_none() && self.front_life.is_none() {
            return Err(None);
        }
        let restores = session.plan.as_ref().is_some_and(|plan| plan.hit.is_some());
        // A prompt with images goes as one of text does: the order of each chunk carries its
        // positions and its part of the vectors.
        if self.accel.is_none()
            || self.head.is_none()
            || session.pages.is_none()
            || !session.is_empty()
            || session.broken
            || session.restored
            || restores != restoring
            || session.reading
        {
            return Err(None);
        }
        if self.warming() && session.client {
            return Err(Some(PassedBy::Reviving));
        }
        let Some(front) = &self.front else {
            // In the gap between a front that went and the next.
            let trying = self.front_life.as_ref().is_some_and(|l| l.trying());
            return Err(Some(match trying {
                true => PassedBy::Reviving,
                false => PassedBy::Dead,
            }));
        };
        if front.dead.is_some() {
            Err(Some(PassedBy::Dead))
        } else if !front.on {
            Err(Some(PassedBy::Off))
        } else if let Some(why) = session.no_pipe {
            Err(Some(why))
        } else if restoring && rest.div_ceil(PREFILL_CHUNK) < SEED_MIN_CHUNKS {
            Err(Some(PassedBy::RestoredShort))
        } else if rest <= 2 * PREFILL_CHUNK {
            Err(Some(PassedBy::Short))
        } else {
            Ok(())
        }
    }

    /// A prompt opens: it goes through the front if it can, and the front counts it either way.
    pub(super) fn open_front_for(&mut self, session: &mut Session, rest: &[u32]) {
        match self.pipe_or_why(session, rest.len(), false) {
            Err(None) => {}
            Err(Some(why)) => self.passed_by(why, rest.len()),
            Ok(()) => self.open_pipe(session, rest),
        }
    }

    /// A prompt of `tokens` reads on one card for `why`: the front attached counts it, or without
    /// one the totals of the fronts that went.
    fn passed_by(&mut self, why: PassedBy, tokens: usize) {
        match (&mut self.front, &mut self.front_gone) {
            (Some(front), _) => front.counters.pass_by(why, tokens),
            (None, Some(gone)) => gone.pass_by(why, tokens),
            (None, None) => {}
        }
    }

    /// Opens the prompt `rest` of `session` on the front. Nothing is read yet. From then on the
    /// session reads its prompt through the front, or on one card after a fault of the front. A
    /// prompt that does not open reads on one card.
    fn open_pipe(&mut self, session: &mut Session, rest: &[u32]) {
        let probe = self.probe.is_some();
        let front = self.front.as_mut().expect("a live front");
        let sizes = front.band.hand_over.clone();
        let images = &session.images;
        match front.open_prompt(session.serial, rest, 0, sizes, probe, None, images) {
            Ok(()) => session.piped = true,
            Err(fault) => front.pass_by(fault, rest.len()),
        }
    }

    /// A prompt `prompt` that restores its start from the kept prefixes, at its first restore. With
    /// a rest of [`SEED_MIN_CHUNKS`] chunks or more the band is sent the blocks and the snapshot of
    /// the hit, takes them on its own thread while this card restores, and reads the rest from the
    /// end of the hit on. Nothing here waits for it.
    pub(super) fn open_seeded_front_for(&mut self, session: &mut Session, prompt: &[u32]) {
        let hit = session.plan.as_ref().and_then(|plan| plan.hit.as_ref());
        let Some(tokens) = hit.map(|hit| hit.tokens) else {
            return;
        };
        let rest = &prompt[tokens.min(prompt.len())..];
        match self.pipe_or_why(session, rest.len(), true) {
            Err(None) => {}
            Err(Some(why)) => self.passed_by(why, rest.len()),
            Ok(()) => {
                let probe = self.probe.is_some();
                let k = self.front.as_ref().expect("attached").layers();
                let seed = self.seed_of(session, k);
                let front = self.front.as_mut().expect("attached");
                let sizes = front.band.hand_over.clone();
                let opened = seed.and_then(|seed| {
                    let (serial, images) = (session.serial, &session.images);
                    let seed = Some(Box::new(seed));
                    front.open_prompt(serial, rest, tokens, sizes, probe, seed, images)
                });
                match opened {
                    Ok(()) => session.piped = true,
                    Err(fault) => front.pass_by(fault, rest.len()),
                }
            }
        }
    }

    /// What the band of `k` layers takes from the hit of `session`: the blocks and the snapshot,
    /// shared, the KV sizes of a block, and where its parts lie in the snapshot.
    fn seed_of(&self, session: &Session, k: usize) -> std::result::Result<Seed, Fault> {
        let refused = |what: &str| Fault::Refused(format!("no seed: {what}"));
        let plan = session.plan.as_ref().ok_or_else(|| refused("no plan"))?;
        let hit = plan.hit.as_ref().ok_or_else(|| refused("no hit"))?;
        let kv_sizes = self
            .kept_block_sizes()
            .ok_or_else(|| refused("no kept prefixes"))?;
        let (context, state) =
            reuse::split_context(&hit.snapshot).ok_or_else(|| refused("a snapshot cut short"))?;
        let mut at = hit.snapshot.len() - state.len();
        let mut pieces = Vec::new();
        for (piece, (_, bytes)) in session.recurrent_parts(&self.stream) {
            if piece.layer().is_none_or(|layer| layer < k) {
                pieces.push((piece, at, bytes));
            }
            at += bytes;
        }
        if at != hit.snapshot.len() {
            return Err(refused("a snapshot of another shape"));
        }
        Ok(Seed {
            tokens: hit.tokens,
            blocks: hit.blocks.clone(),
            snapshot: hit.snapshot.clone(),
            kv_sizes,
            pieces,
            context,
        })
    }

    /// What of `seed` the band does not hold after it was seeded, read back from its card. For
    /// tests: a part that no later bit depends on, such as the tail of a QSA layer at a multiple of
    /// four tokens, which the next chunk of 2,048 tokens zeroes unread, shows here only.
    #[cfg(any(test, feature = "testing"))]
    fn check_seed(
        &self,
        session: &Session,
        seed: &Seed,
        sizes: &[usize],
        qsa: &[usize],
    ) -> Result<()> {
        let read = |address: u64, bytes: usize| -> Result<Vec<u8>> {
            let mut out = vec![0u8; bytes];
            memcpy_dtoh_async(out.as_mut_ptr().cast(), address, bytes, &self.stream)?;
            self.stream.synchronize()?;
            Ok(out)
        };
        self.stream.synchronize()?;
        let mut differ = Vec::new();
        let per_layer = sizes.len().checked_div(qsa.len()).unwrap_or(0);
        if let Some(pages) = &session.pages {
            for (index, block) in seed.blocks.iter().enumerate() {
                for (array, (address, bytes)) in pages.block(index, sizes).into_iter().enumerate() {
                    if read(address, bytes)? != *block.arrays()[array] {
                        let layer = qsa[array / per_layer];
                        let piece = Piece::Kv {
                            layer,
                            array: array % per_layer,
                        };
                        differ.push(format!("{piece} of block {index}"));
                    }
                }
            }
        }
        let parts = session.recurrent_parts(&self.stream);
        for (&(piece, at, bytes), &(_, (address, _))) in seed.pieces.iter().zip(&parts) {
            if read(address, bytes)? != seed.snapshot[at..at + bytes] {
                differ.push(piece.to_string());
            }
        }
        if session.history.context(0) != Some(&seed.context[..]) {
            differ.push("ngram.context".into());
        }
        if differ.is_empty() {
            return Ok(());
        }
        differ.dedup_by(|a, b| a.split(' ').next() == b.split(' ').next());
        Err(RuntimeError::Invalid(format!(
            "the band does not hold what it was seeded with: {}",
            differ.join(", ")
        )))
    }

    /// On the band: puts the start of a prompt that the main model restores into `session` of the
    /// band, from `seed`, through page-locked buffers of its own. Checks first that the KV arrays
    /// of the band are the first of a block and that its parts of the snapshot are where its own
    /// arrays say (rule 6). False if the prompt was let go on the way, which `left` says between
    /// two blocks.
    fn seed(
        &mut self,
        session: &mut Session,
        seed: &Seed,
        hooks: &ReaderHooks,
        buffers: &mut Option<SeedBuffers>,
        left: &dyn Fn() -> bool,
    ) -> Result<bool> {
        #[cfg(any(test, feature = "testing"))]
        if let Some(slow) = &hooks.slow_seed
            && let Some(started) = &slow.started
        {
            let _ = started.send(());
        }
        let refused =
            |what: String| RuntimeError::Invalid(format!("the seed does not fit: {what}"));
        let sizes = match &self.kv {
            Some(kv) => kv.block_bytes(BLOCK as u64),
            None => Some(Vec::new()),
        };
        let sizes = sizes.ok_or_else(|| refused("a block of KV does not end a group".into()))?;
        if !seed.kv_sizes.starts_with(&sizes) {
            return Err(refused(format!(
                "the band keeps blocks of {sizes:?}, the main model {:?}",
                seed.kv_sizes
            )));
        }
        let parts = session.recurrent_parts(&self.stream);
        let own: Vec<_> = parts
            .iter()
            .map(|&(piece, (_, bytes))| (piece, bytes))
            .collect();
        let theirs: Vec<_> = seed
            .pieces
            .iter()
            .map(|&(p, _, bytes)| (p, bytes))
            .collect();
        if own != theirs {
            return Err(refused(differ(&own, &theirs)));
        }
        let alike = |block: &Arc<Block>| {
            let arrays = block.arrays().iter().map(|a| a.len());
            arrays.eq(seed.kv_sizes.iter().copied())
        };
        if !seed.blocks.iter().all(alike) {
            return Err(refused("a kept block of another shape".into()));
        }
        if seed.blocks.len() * BLOCK != seed.tokens || seed.tokens > session.remaining {
            return Err(refused(format!(
                "{} blocks for {} tokens in a session of {}",
                seed.blocks.len(),
                seed.tokens,
                session.remaining
            )));
        }
        // The arrays of each QSA layer of the band, in the order of the block.
        let t = &self.manifest.config.text_config;
        let qsa: Vec<usize> = (0..t.layer_types.len())
            .filter(|&layer| t.layer_types[layer] == LayerType::FullAttention)
            .collect();
        let per_layer = sizes.len().checked_div(qsa.len()).unwrap_or(0);
        let block: usize = sizes.iter().sum();
        let piece = seed.pieces.iter().map(|&(_, _, bytes)| bytes).max();
        let bytes = block.max(piece.unwrap_or(0)).max(1);
        if buffers.as_ref().is_none_or(|b| b.host[0].len() < bytes) {
            *buffers = None;
            *buffers = Some(SeedBuffers::new(&self.stream, bytes)?);
        }
        let buffers = buffers.as_mut().expect("made above");
        session.broken = true;
        session.grow(seed.tokens)?;
        let pages = session.pages.as_ref();
        if let Some(byte) = hooks.seed_fill() {
            // The KV pages too: a page that an earlier prompt left may hold the bytes of the seed
            // already, and then a block left out would not show.
            let fill = vec![byte; bytes];
            let mut all: Vec<(u64, usize)> = parts.iter().map(|&(_, part)| part).collect();
            for index in pages.map_or(0..0, |_| 0..seed.blocks.len()) {
                all.extend(pages.expect("paged").block(index, &sizes));
            }
            for (address, bytes) in all {
                buffers.up(&self.stream, [(address, &fill[..bytes])])?;
            }
        }
        for (index, block) in seed.blocks.iter().enumerate() {
            if left() {
                self.stream.synchronize()?;
                return Ok(false);
            }
            let Some(pages) = pages else {
                break;
            };
            let to = pages.block(index, &sizes).into_iter().enumerate();
            let ours = to.filter(|&(array, _)| hooks.seeds_kv(qsa[array / per_layer]));
            let from =
                |(array, (address, _)): (usize, (u64, usize))| (address, &*block.arrays()[array]);
            buffers.up(&self.stream, ours.map(from))?;
        }
        for (&(piece, at, bytes), &(_, (address, _))) in seed.pieces.iter().zip(&parts) {
            if hooks.seeds_piece(piece) {
                buffers.up(&self.stream, [(address, &seed.snapshot[at..at + bytes])])?;
            }
        }
        if hooks.seeds_context() {
            session.history.resume_slot(0, &seed.context)?;
        }
        #[cfg(any(test, feature = "testing"))]
        if hooks.seed_check {
            self.check_seed(session, seed, &sizes, &qsa)?;
        }
        #[cfg(test)]
        if let Some(reply) = hooks.reply.as_ref().filter(|r| r.chunk.is_none()) {
            reply.before();
        }
        hooks.delay_seed(left);
        if left() {
            self.stream.synchronize()?;
            return Ok(false);
        }
        session.advance(seed.tokens);
        self.stream.synchronize()?;
        self.stream.context().check_err()?;
        session.broken = false;
        Ok(true)
    }

    /// Address and size of everything that a chunk of `tokens` tokens after `past` hands over
    /// from layers `0..k` of `session`, in this order: the hidden rows at `hidden`, the new KV
    /// rows of every QSA layer, rounded outward to the units of each array, and the arrays that
    /// the chunk wrote over (`Session::recurrent`), the PLE history last.
    pub(super) fn hand_over(
        &self,
        session: &Session,
        hidden: u64,
        past: usize,
        tokens: usize,
        k: usize,
        skip: Skip,
    ) -> Result<Vec<(Piece, u64, usize)>> {
        let t = &self.manifest.config.text_config;
        if k > session.layers.len() || k > t.layer_types.len() {
            return Err(RuntimeError::Invalid(format!(
                "no band of {k} layers in a session of {}",
                session.layers.len()
            )));
        }
        let mut out = vec![(Piece::Hidden, hidden, tokens * 4 * 2048 * size_of::<u16>())];
        let mut qsa = 0;
        for (layer, kind) in t.layer_types[..k].iter().enumerate() {
            if *kind != LayerType::FullAttention {
                continue;
            }
            let pages = session.pages.as_ref().ok_or_else(|| {
                RuntimeError::Invalid("a front hands over KV in pages only".into())
            })?;
            let n = pages.arrays_per_layer();
            for array in 0..n {
                let (at, bytes) = pages.rows(qsa * n + array, past, tokens);
                out.push((Piece::Kv { layer, array }, at, bytes));
            }
            qsa += 1;
        }
        let recurrent = session.recurrent_parts(&self.stream).into_iter();
        let ours = recurrent.filter(|(piece, _)| piece.layer().is_none_or(|layer| layer < k));
        out.extend(ours.map(|(piece, (at, bytes))| (piece, at, bytes)));
        out.retain(|&(piece, ..)| skip.keeps(piece));
        Ok(out)
    }

    /// What a band reports when its front is ready.
    fn band_info(&self) -> Result<BandInfo> {
        if self.head.is_some() {
            return Err(RuntimeError::Invalid(
                "a front holds a band of layers, not a whole model".into(),
            ));
        }
        if self.accel.is_none() {
            return Err(RuntimeError::Invalid(
                "a band reads for a front on the resident path only".into(),
            ));
        }
        let layers = self.manifest.config.text_config.num_hidden_layers;
        let session = self.bare_session(PREFILL_CHUNK)?;
        let hand_over = self.hand_over(&session, 0, 0, PREFILL_CHUNK, layers, Skip::default())?;
        Ok(BandInfo {
            checkpoint: self.checkpoint.clone(),
            layers,
            verified_hashes: self.verified_hashes(),
            copies: self.pool.loaded().placement.copies.len(),
            weight_bytes: self.weight_bytes(),
            hand_over: hand_over
                .into_iter()
                .map(|(p, _, bytes)| (p, bytes))
                .collect(),
        })
    }

    /// Reads one chunk of a prompt through every layer of a band, as a prompt read would, and
    /// copies what it hands over into the slot of `order`. Returns once the bytes are there: the
    /// bytes, and what it took while probing. No head, nothing drawn.
    fn read_band_chunk(
        &mut self,
        session: &mut Session,
        order: &Order,
        skip: Skip,
    ) -> Result<(usize, ReaderProbe)> {
        if self.head.is_some() {
            return Err(RuntimeError::Invalid(
                "only a band reads a chunk for a front".into(),
            ));
        }
        let mut accel = self.accel.take().ok_or_else(|| {
            RuntimeError::Invalid("a band reads for a front on the resident path only".into())
        })?;
        let read = self.band_chunk(&mut accel, session, order, skip);
        self.accel = Some(accel);
        read
    }

    fn band_chunk(
        &mut self,
        accel: &mut ResidentAccel,
        session: &mut Session,
        order: &Order,
        skip: Skip,
    ) -> Result<(usize, ReaderProbe)> {
        let _guard = self.workspace.enter();
        session.check()?;
        let (chunk, past) = (&order.tokens[..], order.past);
        if chunk.is_empty()
            || chunk.len() > PREFILL_CHUNK
            || chunk.len() > session.remaining
            || past != session.len()
        {
            return Err(RuntimeError::Invalid(format!(
                "a band of {} tokens read cannot read {} tokens after {past}",
                session.len(),
                chunk.len()
            )));
        }
        // The band holds no images: those of a prompt that has some come with each order, and take
        // the place of the positions of the band and of its embedding.
        let images = order.images.as_ref();
        let carried = images.map_or(0, |c| c.pieces.iter().map(|p| p.rows().len()).sum());
        if !session.images.is_empty()
            || images.is_some_and(|c| c.from != past || c.positions.len() != chunk.len())
        {
            return Err(RuntimeError::Invalid(format!(
                "a band cannot read images of other tokens than the {} after {past}",
                chunk.len()
            )));
        }
        if accel.held.is_none() {
            accel.held = Some(Held::new(&self.stream)?);
        }
        session.broken = true;
        let mut probe = ReaderProbe {
            positions: images.is_some(),
            image_rows: carried / IMAGE_VECTOR_WIDTH,
            ..ReaderProbe::default()
        };
        let started = Instant::now();
        match images {
            Some(c) => self.stage(accel, session, chunk, &c.positions, StageMode::Full)?,
            None => {
                let at = session.positions(past, chunk.len());
                self.stage(accel, session, chunk, &at, StageMode::Full)?
            }
        };
        let staged = accel.staged.take(session.serial);
        let staged = staged.expect("a band holds one prompt, and stages no chunk ahead");
        accel.staged.read_from(staged.slot);
        session.staged.clear();
        let layers = if order.probe {
            probe.stage = started.elapsed();
            idle(&self.stream, accel)?
        } else {
            started
        };
        let held = accel.held.take().expect("held above");
        let start = match images {
            Some(c) => Start::Band(c.clone()),
            None => Start::Embed,
        };
        let read = self.read_layers(accel, &held, staged, session, past, start);
        accel.held = Some(held);
        let x = read?;
        accel.ple_consumed[staged.slot].record(&self.stream)?;
        session.advance(chunk.len());
        #[cfg(feature = "profile-live")]
        {
            crate::profile_live::end();
            crate::profile_live::drain(false)?;
        }
        let copy = if order.probe {
            let now = idle(&self.stream, accel)?;
            probe.layers = now - layers;
            now
        } else {
            started
        };
        let k = self.manifest.config.text_config.num_hidden_layers;
        let hidden = x.device_ptr(&self.stream).0;
        let pieces = self.hand_over(session, hidden, past, chunk.len(), k, skip)?;
        let mut at = 0;
        for (piece, address, bytes) in pieces {
            if at + bytes > order.slot_bytes {
                return Err(RuntimeError::Invalid(format!(
                    "{piece} does not fit a slot of {} bytes",
                    order.slot_bytes
                )));
            }
            let to = (order.slot + at) as *mut c_void;
            memcpy_dtoh_async(to, address, bytes, &self.stream)?;
            at += bytes;
        }
        // Rule 3: the bytes are in the slot before the engine thread hears of them.
        self.synchronize()?;
        self.stream.context().check_err()?;
        drop(x);
        if order.probe {
            probe.copy_down = copy.elapsed();
        }
        session.broken = false;
        Ok((at, probe))
    }

    /// Reads the chunk of a piped prompt that `staged` holds the RoPE of: waits for the front,
    /// copies what it handed over into the session and runs the layers after the band. A fault
    /// of the front, inside, means that nothing of the chunk reached the session: the caller reads
    /// it on this card. An error, outside, is one of this card.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_piped(
        &mut self,
        front: &mut Front,
        accel: &mut ResidentAccel,
        held: &Held,
        staged: Staged,
        session: &mut Session,
        past: usize,
        rest: &[u32],
    ) -> Result<std::result::Result<Scratch<u16>, Fault>> {
        let (chunk, tokens) = (front.chunk_at(past), staged.tokens);
        let probing = self.probe.is_some();
        let waited = Instant::now();
        let received = front.receive(chunk, rest);
        let wait = waited.elapsed();
        front.counters.waited(chunk, wait);
        let (done, carried) = match received {
            Ok(done) => done,
            Err(fault) => return Ok(Err(fault)),
        };
        session.grow(tokens)?;
        let x = crate::workspace::uninit::<u16>(&self.stream, tokens * 4 * 2048)?;
        let hidden = x.device_ptr(&self.stream).0;
        let skip = front.skip();
        let pieces = self.hand_over(session, hidden, past, tokens, front.layers(), skip)?;
        if let Err(fault) = front.fits(&done, &pieces) {
            return Ok(Err(fault));
        }
        // What a round before the next read may take for free: a wait that ended in a chunk that
        // fits, and not in the first of a prompt, which no round before it ran beside: that one
        // waits for the band to read from the start, or to be seeded. One that ran into a deadline
        // or a fault is not counted at all.
        if chunk > 0 {
            self.band_wait += wait;
        }
        let copying = probing.then(|| idle(&self.stream, accel)).transpose()?;
        front.copy_up(&done, &pieces, &self.stream)?;
        let reading = probing.then(|| idle(&self.stream, accel)).transpose()?;
        let start = Start::At(front.layers(), x, carried);
        let x = self.read_layers(accel, held, staged, session, past, start)?;
        if let (Some(copying), Some(reading)) = (copying, reading) {
            let back = idle(&self.stream, accel)? - reading;
            session.report.chunks.push(PipeProbe {
                chunk,
                tokens,
                wait,
                copy_up: reading - copying,
                back,
                reader: done.probe,
            });
        }
        session.report.piped += 1;
        if chunk == 0 {
            session.report.seeded = front.seeded();
        }
        front.counters.tokens += tokens as u64;
        Ok(Ok(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_front_whose_band_cannot_be_built_says_why() {
        let err = Front::spawn(|reader| reader.fail("no second card"), TIMEOUT).err();
        let err = err.expect("refused").to_string();
        assert!(
            err.contains("the front is not ready: no second card"),
            "{err}"
        );
        let err = Front::spawn(|_| panic!("the test asked for it"), TIMEOUT).err();
        let err = err.expect("refused").to_string();
        assert!(err.contains("ended without a word"), "{err}");
    }

    #[test]
    fn a_front_waits_for_its_band_until_its_deadline_only() {
        let (late, wait) = mpsc::channel::<()>();
        let started = Instant::now();
        let build = move |reader: Reader| {
            let _ = wait.recv();
            reader.fail("too late");
        };
        let err = Front::spawn(build, Duration::from_millis(100)).err();
        let err = err.expect("refused").to_string();
        assert!(err.contains("no word within 100 ms"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(late);
    }

    #[test]
    fn a_band_that_a_second_card_cannot_read_alone_is_refused_first() {
        let nowhere = PathBuf::from("no-such-checkpoint");
        for k in [0, 1, 40] {
            let (dir, manifest) = (nowhere.clone(), nowhere.clone());
            let open = Front::open(dir, manifest, k, 1, LIMITS, KvOptions::default(), TIMEOUT);
            let err = open.err().expect("refused").to_string();
            assert!(err.contains("a band holds layers 0..k"), "{k}: {err}");
        }
    }

    #[test]
    fn a_test_leaves_out_what_it_names_and_nothing_else() {
        let all = [
            Piece::Hidden,
            Piece::Kv { layer: 3, array: 0 },
            Piece::Kv { layer: 3, array: 3 },
            Piece::Kv { layer: 7, array: 0 },
            Piece::Conv(0),
            Piece::State(0),
            Piece::Tail(3),
            Piece::PleHistory,
        ];
        let kept = |skip: Skip| all.iter().filter(|&&p| skip.keeps(p)).count();
        assert_eq!(kept(Skip::default()), all.len());
        let kv = Skip {
            kv_of: Some(3),
            piece: None,
        };
        assert_eq!(kept(kv), all.len() - 2);
        let tail = Skip {
            kv_of: None,
            piece: Some(Piece::Tail(3)),
        };
        assert!(!tail.keeps(Piece::Tail(3)) && tail.keeps(Piece::Tail(7)));
        assert_eq!(kept(tail), all.len() - 1);
        let fp8 = [(Piece::Hidden, 8), (Piece::Kv { layer: 3, array: 3 }, 2)];
        let bf16 = [(Piece::Hidden, 8), (Piece::Kv { layer: 3, array: 2 }, 4)];
        assert_eq!(
            differ(&fp8, &bf16),
            "it hands over 2 pieces of 10 bytes, the main model expects 2 of 12: 03.kv3 of 2 \
             bytes where it expects 03.kv2 of 4"
        );
        assert!(differ(&fp8, &fp8[..1]).ends_with("one list is longer"));
        let names: Vec<String> = all.iter().map(Piece::to_string).collect();
        assert_eq!(names[1], "03.kv0");
        assert_eq!(names[7], "ple.history");
    }

    #[test]
    fn every_prompt_counts_once_by_its_reason() {
        let mut counters = FrontCounters::default();
        counters.pass_by(PassedBy::Short, 100);
        counters.pass_by(PassedBy::Off, 7000);
        counters.pass_by(PassedBy::Off, 9000);
        counters.pass_by(PassedBy::Cancelled, 6200);
        counters.pass_by(PassedBy::Reviving, 3);
        counters.pass_by(PassedBy::Between, 40);
        assert_eq!(counters.passed_by, [1, 0, 0, 0, 2, 1, 1, 1]);
        let tokens = [100, 0, 0, 0, 16_000, 6200, 3, 40];
        assert_eq!(counters.passed_by_tokens, tokens);
        let names = PassedBy::ALL.map(PassedBy::name);
        let want = [
            "short",
            "restored_short",
            "refused",
            "dead",
            "off",
            "cancelled",
            "reviving",
            "between",
        ];
        assert_eq!(names, want);
        for (i, why) in PassedBy::ALL.into_iter().enumerate() {
            assert_eq!(why as usize, i);
        }
    }

    /// The totals of two fronts add what they count, keep the longest wait of both, and leave the
    /// gauges.
    #[test]
    fn the_totals_of_two_fronts_add_their_counters_and_keep_the_longest_wait() {
        let ms = Duration::from_millis;
        let mut first = FrontCounters::default();
        first.pass_by(PassedBy::Dead, 9000);
        first.waited(0, ms(40));
        first.waited(1, ms(5));
        (first.prompts, first.tokens, first.fell_back) = (3, 18_000, 1);
        (first.deaths, first.hangs, first.revive_tries) = (1, 1, 2);
        let mut second = FrontCounters {
            up: true,
            layers: 10,
            band_peak_bytes: 77,
            band_kv_pages: 4,
            ..FrontCounters::default()
        };
        second.pass_by(PassedBy::Reviving, 7000);
        second.waited(0, ms(30));
        second.waited(1, ms(60));
        (second.prompts, second.revives) = (2, 1);
        let mut total = second.clone();
        total.add(&first);
        assert_eq!((total.up, total.layers, total.band_kv_pages), (true, 10, 4));
        assert_eq!(total.band_peak_bytes, 77);
        assert_eq!(
            (total.prompts, total.tokens, total.fell_back),
            (5, 18_000, 1)
        );
        assert_eq!(total.passed_by, [0, 0, 0, 1, 0, 0, 1, 0]);
        assert_eq!(total.passed_by_tokens[PassedBy::Reviving as usize], 7000);
        assert_eq!((total.waits, total.waits_first), (4, 2));
        assert_eq!((total.wait, total.wait_first), (ms(135), ms(70)));
        assert_eq!(total.wait_longest, ms(60));
        let deaths = (total.deaths, total.hangs, total.revive_tries, total.revives);
        assert_eq!(deaths, (1, 1, 2, 1));
    }

    #[test]
    fn every_field_of_a_front_total_and_of_a_warm_up() {
        let ms = Duration::from_millis;
        let after = FrontCounters {
            up: true,
            layers: 2,
            prompts: 3,
            tokens: 4,
            seeded_tokens: 5,
            passed_by: [6, 7, 8, 9, 10, 11, 12, 13],
            passed_by_tokens: [13, 14, 15, 16, 17, 18, 19, 20],
            fell_back: 20,
            wait: ms(21),
            band_peak_bytes: 22,
            waits: 23,
            waits_first: 24,
            wait_first: ms(25),
            wait_longest: ms(26),
            band_kv_pages: 27,
            deaths: 28,
            hangs: 29,
            revive_tries: 30,
            revives: 31,
        };
        let mut total = FrontCounters::default();
        total.add(&after);
        assert_eq!(
            total,
            FrontCounters {
                up: false,
                layers: 0,
                band_peak_bytes: 0,
                band_kv_pages: 0,
                ..after.clone()
            }
        );

        let before = FrontCounters {
            prompts: 1,
            tokens: 6,
            seeded_tokens: 2,
            passed_by: [2, 4, 6, 8, 10, 12, 14, 3],
            passed_by_tokens: [7, 6, 5, 4, 3, 2, 1, 9],
            fell_back: 3,
            wait: ms(4),
            waits: 5,
            waits_first: 6,
            wait_first: ms(30),
            ..FrontCounters::default()
        };
        let mut base = FrontCounters::default();
        base.add_warm_up(&before, &after);
        assert_eq!(
            base,
            FrontCounters {
                prompts: 2,
                tokens: 0,
                seeded_tokens: 3,
                passed_by: [4, 3, 2, 1, 0, 0, 0, 10],
                passed_by_tokens: [6, 8, 10, 12, 14, 16, 18, 11],
                fell_back: 17,
                wait: ms(17),
                waits: 18,
                waits_first: 18,
                wait_first: Duration::ZERO,
                ..FrontCounters::default()
            }
        );
    }

    /// The nine labels of `rllm:front_state`, in this order.
    #[test]
    fn the_states_of_a_front_have_the_labels_of_the_interface() {
        let names = FrontState::ALL.map(FrontState::name);
        let want = [
            "live",
            "off",
            "absent",
            "busy",
            "too_small",
            "failed",
            "dead",
            "hung",
            "reviving",
        ];
        assert_eq!(names, want);
        assert_eq!(PassedBy::COUNT, 8);
        let late = [PassedBy::Cancelled, PassedBy::Reviving, PassedBy::Between];
        assert_eq!(late.map(|why| why as usize), [5, 6, 7]);
        let names = ["cancelled", "reviving", "between"];
        assert_eq!(late.map(PassedBy::name), names);
    }

    /// Tries 30, 60 and 120 s after a death, at most three in any hour, also across deaths. A clock
    /// that the test moves.
    #[test]
    fn a_dead_front_is_tried_again_after_30_60_120_s_and_three_times_an_hour() {
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let mut b = Backoff::new(REVIVE_FIRST, REVIVES_PER_HOUR);
        assert_eq!(b.next(), None);
        b.died(t0);
        assert!(!b.due(t0 + s(29)) && b.due(t0 + s(30)));
        b.tried(t0 + s(30));
        assert_eq!(b.next(), Some(t0 + s(60)));
        b.tried(t0 + s(60));
        assert_eq!(b.next(), Some(t0 + s(120)));
        b.tried(t0 + s(120));
        // Three in the hour: the fourth waits for the first to be an hour old.
        assert_eq!(b.next(), Some(t0 + s(30 + 3600)));
        // It came back, and died again: 30 s again, but still three an hour.
        b.revived();
        assert_eq!(b.next(), None);
        b.died(t0 + s(200));
        assert_eq!(b.next(), Some(t0 + s(30 + 3600)));
        let mut fresh = Backoff::new(REVIVE_FIRST, REVIVES_PER_HOUR);
        fresh.died(t0);
        fresh.tried(t0 + s(30));
        fresh.revived();
        fresh.died(t0 + s(500));
        assert_eq!(fresh.next(), Some(t0 + s(530)));
        assert_eq!(Backoff::new(REVIVE_FIRST, 0).next(), None);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gpu_a_warning_that_panics_cannot_free_a_live_slot() -> Result<()> {
        let (ctx, _) = crate::model::testing::device()?;
        // This process leaves one byte pinned, as it would for a reader still writing.
        let host = MappedPinnedBuffer::alloc_zeroed(&ctx, 1)?;
        let mut slots = [Slot::new(host, CuEvent::new(&ctx)?)];
        let warning = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            leave_slots(&mut slots, 2, || panic!("cannot print the warning"));
        }));
        assert!(warning.is_err());
        assert!(slots[0].host.is_none(), "the slot would be freed on unwind");
        Ok(())
    }

    #[test]
    fn a_band_must_match_the_checkpoint_of_the_loaded_model() -> Result<()> {
        let (dir, _, manifest) = crate::model::testing::checkpoint()?;
        let read = |name| Checkpoint::read(&dir.0, &manifest, name);
        let main = read("saved")?;
        main.check(&read("saved")?)?;
        let path = dir.0.join(&manifest.files[0].file);
        let shard = std::fs::File::options().write(true).open(path)?;
        shard.set_modified(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(60))?;
        let changed = read("saved")?;
        assert_eq!(main.shards[0].1, changed.shards[0].1);
        assert!(
            main.check(&changed)
                .unwrap_err()
                .to_string()
                .contains("shard")
        );
        assert!(main.unchanged().is_err());
        assert!(changed.check(&read("other manifest")?).is_err());
        let mut different = read("saved")?;
        different.headers[0] ^= 1;
        assert!(changed.check(&different).is_err());
        shard.set_len(changed.shards[0].1 + 1)?;
        assert!(changed.check(&read("saved")?).is_err());
        Ok(())
    }

    fn with_replies() -> (Front, Replies) {
        let (tell, take) = mpsc::channel();
        let front = Front::spawn(
            move |reader| {
                tell.send(reader.answers.clone()).unwrap();
                ready_band(reader);
            },
            TIMEOUT,
        )
        .unwrap();
        (front, take.recv().unwrap())
    }

    fn pending(opened: bool) -> Prompt {
        Prompt {
            tag: 2,
            serial: 7,
            start: 0,
            tokens: 4 * PREFILL_CHUNK,
            chunks: 4,
            next: usize::from(opened),
            sent: 2,
            ordered: VecDeque::new(),
            images: Vec::new(),
            skip: Skip::default(),
            probe: false,
            seeded: false,
            opened,
            counted: false,
        }
    }

    #[test]
    fn a_late_reader_gets_one_hang_even_with_more_long_prompts() {
        let hang = Duration::from_secs(1);
        let long = vec![0; 3 * PREFILL_CHUNK];
        for new_work in [false, true] {
            let (mut front, send) = with_replies();
            front.set_timeout(hang);
            front.set_hang(hang);
            front.epoch = Instant::now() - 2 * hang;
            front.released_at = front.epoch;
            front.busy.store(1, Ordering::Release);
            front.prompt = Some(pending(true));
            front.outstanding = 3;
            let before = Instant::now();
            front.fall_back(Fault::Late("chunk 0".into()));
            let after = Instant::now();
            let released = front.released_at;
            assert!((before..=after).contains(&released));
            front.tend(after);
            assert!(front.live(), "the wait of the prompt does not count");

            // Each drain hears an earlier reply but times out before the last one.
            for i in 1..=3 {
                front.begin();
                send.send(FromReader::Skipped { pages: 0 }).unwrap();
                front.until = Instant::now();
                let fault = front
                    .open_prompt(i, &long, 0, vec![], false, None, &[])
                    .unwrap_err();
                assert!(matches!(fault, Fault::Refused(_)), "{fault:?}");
                front.pass_by(fault, long.len());
                assert_eq!(front.released_at, released);
                front.tend(before + hang * i as u32 / 3);
                assert!(front.live());
            }
            let mut start = after;
            if new_work {
                front.busy.store(0, Ordering::Release);
                front.tend(after + hang + TEND);
                assert!(front.live());
                start = after + 2 * hang;
                let at = (start - front.epoch).as_nanos() as u64 + 1;
                front.busy.store(at, Ordering::Release);
                front.tend(start + hang);
                assert!(front.live(), "new work gets the full hang");
            }
            front.tend(start + hang + TEND);
            assert!(front.hung && !front.live());
        }
    }

    #[test]
    fn a_chunk_answered_between_begin_and_the_first_poll_counts_as_heard() {
        for during in [false, true] {
            let (mut front, send) = with_replies();
            front.set_timeout(Duration::from_millis(20));
            if during {
                front.begin();
            }
            send.send(FromReader::Done {
                tag: 1,
                chunk: 1,
                bytes: 0,
                probe: ReaderProbe::default(),
                peak: [0; 3],
                pages: 1,
                late: true,
            })
            .unwrap();
            if !during {
                front.begin();
            }
            front.outstanding = 1;
            front.drain(None, &mut None).unwrap();
            front.prompt = Some(pending(false));
            front.outstanding = 1;
            let Err(fault) = front.wait_for(0) else {
                panic!("no chunk was sent")
            };
            assert_eq!(matches!(fault, Fault::Late(_)), during, "{fault:?}");
            assert_eq!(matches!(fault, Fault::Dead(_)), !during);
            assert_eq!(front.heard, during);
        }
    }

    #[test]
    fn idle_turns_take_releases_and_errors_without_a_new_prompt() {
        let (mut front, send) = with_replies();
        front.pages = 4;
        front.outstanding = 3;
        send.send(FromReader::Skipped { pages: 0 }).unwrap();
        send.send(FromReader::Released { pages: 0 }).unwrap();
        front.tend(Instant::now());
        assert_eq!(front.counters().band_kv_pages, 0);
        assert!(front.live());
        assert_eq!(front.outstanding, 1);
        send.send(FromReader::Failed {
            tag: 2,
            chunk: Some(1),
            error: "read failed".into(),
            pages: 0,
        })
        .unwrap();
        front.tend(Instant::now());
        assert!(front.error().unwrap().contains("read failed"));
    }

    #[test]
    fn a_failed_chunk_of_a_cancelled_prompt_ends_the_front() {
        for opened in [false, true] {
            for settle in [false, true] {
                let (mut front, send) = with_replies();
                front.begin();
                front.prompt = Some(pending(opened));
                front.outstanding = 1;
                let fail = || {
                    send.send(FromReader::Failed {
                        tag: 2,
                        chunk: Some(1),
                        error: "read failed".into(),
                        pages: 0,
                    })
                    .unwrap()
                };
                if settle {
                    fail();
                }
                front.cancel(7);
                if !settle {
                    fail();
                }
                send.send(FromReader::Released { pages: 0 }).unwrap();
                if settle {
                    assert!(front.settle().is_err());
                } else {
                    let fault = front.drain(None, &mut None).unwrap_err();
                    assert!(matches!(fault, Fault::Dead(_)));
                    front.pass_by(fault, 5);
                }
                assert!(!front.live());
                assert_eq!(
                    front.counters.passed_by[PassedBy::Cancelled as usize],
                    u64::from(!opened)
                );
                assert_eq!(front.counters.prompts, u64::from(opened));
            }
        }
    }

    /// A band that says it is ready at once, and ends when told to stop: no card.
    fn ready_band(reader: Reader) {
        let info = BandInfo {
            checkpoint: Arc::default(),
            layers: 2,
            verified_hashes: 0,
            copies: 0,
            weight_bytes: Vec::new(),
            hand_over: Vec::new(),
        };
        let _ = reader.answers.send(FromReader::Ready(Ok(info)));
        while let Ok(message) = reader.orders.recv() {
            if matches!(message, ToReader::Stop) {
                return;
            }
        }
    }

    /// What [`Model::tend_front`] keeps for a model, with the backoff of [`Backoff`].
    fn life() -> FrontLife {
        let nowhere = PathBuf::from("no-such-checkpoint");
        let revive = Revive::new(nowhere.clone(), nowhere, FrontOptions::new(2, 0));
        FrontLife::new(revive, None)
    }

    /// A thread that lives until the sender goes.
    fn lingering() -> (mpsc::Sender<()>, JoinHandle<()>) {
        let (tell, wait) = mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            let _ = wait.recv();
        });
        (tell, thread)
    }

    /// Waits until `thread` ended, for a test.
    fn ended(stopping: &Stopping) {
        let started = Instant::now();
        while stopping.thread.as_ref().is_some_and(|t| !t.is_finished()) {
            assert!(started.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The backoff in the turns of [`Model::tend_front`], without a GPU and on a clock that the
    /// test moves: the first try 30 s after the turn that found the front dead, then 60 and 120 s
    /// after it while they fail, at most three in an hour; none while a prompt is on its way, and
    /// none while a thread of the front that went or of a try lives, however due; after a try that
    /// brings the front back, the next death is tried 30 s after it again.
    #[test]
    fn the_turns_of_a_dead_front_try_it_by_the_backoff_and_never_beside_a_thread() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut life = life();
        let mut gone = FrontCounters::default();
        let never = |_: &Revive| -> std::result::Result<_, String> { panic!("a try") };
        let fails = |_: &Revive| -> std::result::Result<_, String> { Err("no band".into()) };
        let idle = |step: Step| assert!(matches!(step, Step::Idle));
        // Found dead at t0; found dead again later changes nothing.
        life.died(at(0));
        life.died(at(10));
        idle(life.turn(at(29), false, true, &mut gone, never));
        // Due, but a prompt is on its way, or a front is attached.
        idle(life.turn(at(30), false, false, &mut gone, never));
        idle(life.turn(at(30), true, true, &mut gone, never));
        assert_eq!(life.state(), FrontState::Dead);
        let mut tries = Vec::new();
        for s in (29..=125).chain(235..=245).chain([3629, 3630]) {
            let before = gone.revive_tries;
            idle(life.turn(at(s), false, true, &mut gone, fails));
            if gone.revive_tries > before {
                tries.push(s);
            }
        }
        assert_eq!(tries, [30, 60, 120, 3630], "{gone:?}");
        assert!(matches!(life.attempt, Attempt::None));
        assert_eq!(life.state(), FrontState::Dead);

        // A thread that lives: no try, however due, until it ended.
        let (tell, thread) = lingering();
        let stopping = Stopping {
            thread: Some(thread),
            slots: Vec::new(),
            idle: true,
            since: at(3631),
            layers: 2,
        };
        life.stopping.push(Stopped {
            stopping,
            hung: false,
            counts: false,
        });
        for s in [3700, 7000, 9000] {
            idle(life.turn(at(s), false, true, &mut gone, never));
        }
        assert_eq!(gone.revive_tries, 4);
        drop(tell);
        ended(&life.stopping[0].stopping);
        // The turn that frees it tries at once: it was due long ago.
        let ok = |_: &Revive| {
            let (tell, asked) = mpsc::channel();
            tell.send(Front::opening(ready_band, TIMEOUT)).unwrap();
            Ok(asked.into())
        };
        idle(life.turn(at(9001), false, true, &mut gone, ok));
        assert!(life.stopping.is_empty());
        assert_eq!(gone.revive_tries, 5);
        assert_eq!(life.state(), FrontState::Reviving);
        // The answer of the card, then the band, which is placed and warms up.
        let started = Instant::now();
        let (front, since) = loop {
            match life.turn(at(9002), false, true, &mut gone, never) {
                Step::Loaded { front, since } => break (front, since),
                Step::Idle => {}
            }
            assert!(started.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(2));
        };
        let Place::Attach(front, _) = life.place(front, since, at(9002), true, true) else {
            panic!("between prompts, with room")
        };
        drop(front);
        life.revived(&mut gone);
        assert_eq!((gone.revive_tries, gone.revives), (5, 1));
        assert_eq!(life.state(), FrontState::Dead);

        // Back, then dead again: 30 s after this death, then 60.
        life.died(at(20_000));
        let mut tries = Vec::new();
        for s in 20_000..=20_061 {
            let before = gone.revive_tries;
            idle(life.turn(at(s), false, true, &mut gone, fails));
            if gone.revive_tries > before {
                tries.push(s);
            }
        }
        assert_eq!(tries, [20_030, 20_060]);
    }

    /// Starts a try at `at` whose band `build` builds, and takes it to loading.
    fn loading(
        life: &mut FrontLife,
        gone: &mut FrontCounters,
        at: Instant,
        build: impl FnOnce(Reader) + Send + 'static,
    ) {
        let opening = Front::opening(build, TIMEOUT);
        let ask = |_: &Revive| {
            let (tell, asked) = mpsc::channel();
            tell.send(opening).unwrap();
            Ok(asked.into())
        };
        let tries = gone.revive_tries;
        assert!(matches!(life.turn(at, false, true, gone, ask), Step::Idle));
        assert_eq!(gone.revive_tries, tries + 1, "due at {at:?}");
        let never = |_: &Revive| -> std::result::Result<_, String> { panic!("a try") };
        assert!(matches!(
            life.turn(at, false, true, gone, never),
            Step::Idle
        ));
        assert!(matches!(life.attempt, Attempt::Loading { .. }));
    }

    /// The thread of a band that a try loads: one that does not load in time, one that fails and
    /// ends late, and one that answers something else first. Each try fails, the turn does not wait
    /// for the thread, and no try starts until the thread ended, however due; the one that does not
    /// load is `hung` once it outlives the hang.
    #[test]
    fn a_band_that_a_try_cannot_use_keeps_its_thread_from_the_next_try() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let never = |_: &Revive| -> std::result::Result<_, String> { panic!("a try") };
        let idle = |step: Step| assert!(matches!(step, Step::Idle));
        let within = FrontOptions::new(2, 0).ready_within.as_secs();

        // Not loaded in time: stuck until the test lets it go.
        let mut life = life();
        let mut gone = FrontCounters::default();
        life.died(t0);
        let (tell, wait) = mpsc::channel::<()>();
        loading(&mut life, &mut gone, at(30), move |reader: Reader| {
            let _ = wait.recv();
            reader.fail("too late");
        });
        idle(life.turn(at(30 + within), false, true, &mut gone, never));
        assert!(matches!(life.attempt, Attempt::Loading { .. }));
        idle(life.turn(at(31 + within), false, true, &mut gone, never));
        assert!(matches!(life.attempt, Attempt::None), "the try failed");
        assert_eq!(life.stopping.len(), 1, "its thread is kept");
        assert_eq!(life.state(), FrontState::Dead);
        for s in [within + 60, within + 600, within + 3600] {
            idle(life.turn(at(s), false, true, &mut gone, never));
        }
        assert_eq!(life.state(), FrontState::Hung);
        assert_eq!((gone.revive_tries, gone.hangs), (1, 0));
        drop(tell);
        ended(&life.stopping[0].stopping);
        let fails = |_: &Revive| -> std::result::Result<_, String> { Err("no band".into()) };
        idle(life.turn(at(within + 3601), false, true, &mut gone, fails));
        assert!(life.stopping.is_empty());
        assert_eq!(gone.revive_tries, 2, "the next try once it ended");

        // Failed, and ends late; answered something else first.
        let linger = Duration::from_millis(500);
        let late = move |reader: Reader| {
            let _ = reader
                .answers
                .send(FromReader::Ready(Err("no band".into())));
            std::thread::sleep(linger);
        };
        let odd = |reader: Reader| {
            let _ = reader.answers.send(FromReader::Released { pages: 0 });
            while let Ok(message) = reader.orders.recv() {
                if matches!(message, ToReader::Stop) {
                    return;
                }
            }
        };
        type Build = Box<dyn FnOnce(Reader) + Send>;
        let cases: [(&str, Build); 2] = [
            ("no band", Box::new(late)),
            ("before it was ready", Box::new(odd)),
        ];
        for (said, build) in cases {
            let mut life = self::life();
            let mut gone = FrontCounters::default();
            life.died(t0);
            loading(&mut life, &mut gone, at(30), build);
            let started = Instant::now();
            loop {
                idle(life.turn(at(31), false, true, &mut gone, never));
                if matches!(life.attempt, Attempt::None) {
                    break;
                }
                assert!(started.elapsed() < Duration::from_secs(10), "{said}");
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(
                started.elapsed() < linger,
                "{said}: the turn waited for the thread"
            );
            assert_eq!(life.stopping.len(), 1, "{said}");
            // Not due yet: 60 s after the death.
            idle(life.turn(at(59), false, true, &mut gone, never));
            if let Some(stopped) = life.stopping.first() {
                ended(&stopped.stopping);
            }
            idle(life.turn(at(91), false, true, &mut gone, fails));
            assert!(life.stopping.is_empty(), "{said}");
            assert_eq!(gone.revive_tries, 2, "{said}");
        }
    }

    #[test]
    fn a_try_cannot_leave_an_opening_in_the_queue_after_the_last_poll() {
        let (tell, asked) = ask_channel();
        assert!(matches!(asked.try_recv(), Err(TryRecvError::Empty)));
        let (stop, stopped) = mpsc::channel();
        let opening = Front::opening(
            move |reader| {
                stop.send(matches!(reader.orders.recv(), Ok(ToReader::Stop)))
                    .unwrap();
            },
            TIMEOUT,
        );
        // Between the empty poll and the drop: nobody will take this answer.
        let Err(mpsc::TrySendError::Full(opening)) = tell.try_send(opening) else {
            panic!("an unread opening escaped the thread that asks");
        };
        drop(asked);
        answer(&tell, opening);
        assert!(stopped.recv().unwrap());
    }

    /// A try whose question to the card gets no answer, as in a driver that hangs, fails after
    /// [`ASK`]; no try starts while the thread that asks lives, however due, and it is `hung` once
    /// it outlives the hang. When the card answers after all, the band that the thread started to
    /// load is stopped, and the thread ends after it: no band loads beside the next try.
    #[test]
    fn a_try_whose_card_does_not_answer_fails_and_keeps_the_thread_that_asks() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let never = |_: &Revive| -> std::result::Result<_, String> { panic!("a try") };
        let idle = |step: Step| assert!(matches!(step, Step::Idle));
        let mut life = life();
        let mut gone = FrontCounters::default();
        life.died(t0);
        let (driver, stuck) = mpsc::channel::<()>();
        let (band_gone, band_ended) = mpsc::channel::<()>();
        let ask = move |_: &Revive| {
            let (tell, asked) = ask_channel();
            let thread = std::thread::spawn(move || {
                let _ = stuck.recv();
                let build = move |reader: Reader| {
                    ready_band(reader);
                    // A band that takes its time to free its card.
                    std::thread::sleep(Duration::from_millis(200));
                    let _ = band_gone.send(());
                };
                answer(&tell, Front::opening(build, TIMEOUT));
            });
            Ok(Asked {
                answer: asked,
                thread: Some(thread),
            })
        };
        idle(life.turn(at(30), false, true, &mut gone, ask));
        let ask = ASK.as_secs();
        idle(life.turn(at(30 + ask), false, true, &mut gone, never));
        assert!(matches!(life.attempt, Attempt::Asking { .. }));
        assert_eq!(life.state(), FrontState::Reviving);
        idle(life.turn(at(31 + ask), false, true, &mut gone, never));
        assert!(matches!(life.attempt, Attempt::None), "the try failed");
        assert_eq!(life.stopping.len(), 1, "the thread that asks is kept");
        for s in [ask + 60, ask + 600, ask + 3600] {
            idle(life.turn(at(s), false, true, &mut gone, never));
        }
        assert_eq!(life.state(), FrontState::Hung);
        assert_eq!((gone.revive_tries, gone.hangs), (1, 0));
        // The card answers: the band starts, finds nobody, stops; then the thread ends.
        drop(driver);
        ended(&life.stopping[0].stopping);
        band_ended
            .try_recv()
            .expect("the band ended before the thread that asks");
        let fails = |_: &Revive| -> std::result::Result<_, String> { Err("no band".into()) };
        idle(life.turn(at(ask + 3601), false, true, &mut gone, fails));
        assert!(life.stopping.is_empty());
        assert_eq!(gone.revive_tries, 2, "the next try once it ended");
    }

    /// A loaded band holds new prompts back only while prompts are on their way. Between prompts
    /// with no room in the KV for the warm-up it waits for a later turn and holds nothing back, and
    /// is attached once there is room; for [`HOLD`] at most, then the try fails.
    #[test]
    fn a_loaded_band_without_room_waits_and_holds_no_prompt_back() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut life = life();
        let band = || {
            Box::new(
                Front::opening(ready_band, TIMEOUT)
                    .unwrap()
                    .wait(TIMEOUT)
                    .unwrap(),
            )
        };
        let held = |place: &Place| matches!(place, Place::Hold);
        let waits = |place: &Place| matches!(place, Place::Wait);
        // Prompts on their way: it holds them back.
        let place = life.place(band(), at(0), at(1), false, false);
        assert!(held(&place));
        // Between prompts without room: it waits, nothing held back, and keeps the band.
        let Attempt::Loaded { front, since } = std::mem::replace(&mut life.attempt, Attempt::None)
        else {
            panic!("kept")
        };
        let place = life.place(front, since, at(2), true, false);
        assert!(waits(&place), "no room: wait, no hold");
        assert!(
            matches!(life.attempt, Attempt::Loaded { .. }),
            "the band is kept"
        );
        let Attempt::Loaded { front, since } = std::mem::replace(&mut life.attempt, Attempt::None)
        else {
            panic!("kept")
        };
        assert!(matches!(
            life.place(front, since, at(3), true, true),
            Place::Attach(..)
        ));
        // Without room for longer than HOLD: the try fails, its band stops.
        let hold = HOLD.as_secs();
        assert!(waits(&life.place(band(), at(0), at(hold), true, false)));
        let Attempt::Loaded { front, since } = std::mem::replace(&mut life.attempt, Attempt::None)
        else {
            panic!("kept")
        };
        assert!(waits(&life.place(front, since, at(hold + 1), true, false)));
        assert!(matches!(life.attempt, Attempt::None));
        assert_eq!(life.stopping.len(), 1);
    }

    #[test]
    fn a_band_past_hold_is_too_late_even_when_room_is_free_now() {
        let mut life = life();
        let band = Front::spawn(ready_band, TIMEOUT).unwrap();
        let since = Instant::now();
        let now = since + HOLD + Duration::from_nanos(1);
        let place = life.place(Box::new(band), since, now, true, true);
        assert!(matches!(place, Place::Wait), "attached past HOLD");
        assert_eq!(life.stopping.len(), 1);
    }

    /// The band of a try warms up on, with the deadline `W` and the hang of the front that died,
    /// and takes back the deadline and the switch of that front after it, switched off or on.
    #[test]
    fn a_band_warms_up_on_and_takes_the_switch_of_the_front_that_died_after_it() {
        let t0 = Instant::now();
        for on in [false, true] {
            let mut life = life();
            let (timeout, hang) = (Duration::from_millis(100), Duration::from_secs(7));
            life.settings = Some(Settings { timeout, hang, on });
            let band = Box::new(
                Front::opening(ready_band, TIMEOUT)
                    .unwrap()
                    .wait(TIMEOUT)
                    .unwrap(),
            );
            let Place::Attach(front, settings) = life.place(band, t0, t0, true, true) else {
                panic!("between prompts, with room")
            };
            assert!(front.on, "on for the warm-up");
            assert_eq!(front.timeout, life.revive.warm_up.max(timeout));
            assert_eq!(front.hang, hang);
            assert_eq!(
                (settings.timeout, settings.hang, settings.on),
                (timeout, hang, on)
            );
        }
    }

    #[test]
    fn a_stopping_reader_gets_the_full_hang_after_the_stop_order() {
        fn track(life: &mut FrontLife, front: Front, now: Instant) {
            life.track(front.stop(), now);
        }
        for stop in [FrontLife::went, FrontLife::stop, track] {
            let mut life = life();
            let mut gone = FrontCounters::default();
            let (tell, wait) = mpsc::channel::<()>();
            let front = Front::spawn(
                move |reader| {
                    ready_band(reader);
                    let _ = wait.recv();
                },
                TIMEOUT,
            )
            .unwrap();

            // The turn started before the main stream was idle.
            let before = Instant::now();
            stop(&mut life, front, before - TEND);
            let after = Instant::now();
            let hang = life.hang();
            life.poll_stopping(before + hang, &mut gone);
            assert_eq!(life.state(), FrontState::Dead);
            life.poll_stopping(after + hang + TEND, &mut gone);
            assert_eq!(life.state(), FrontState::Hung);
            drop(tell);
            ended(&life.stopping[0].stopping);
        }
    }

    /// The reader of a front that went and outlives the hang is `hung` from the same turn that
    /// counts it in `hangs`, never before; and one that ends before that turn is no hang at all.
    #[test]
    fn a_reader_that_hangs_is_hung_from_the_turn_that_counts_it() {
        // Told to stop longer than the hang ago, on the clock that reads the label.
        let t0 = Instant::now()
            .checked_sub(HANG + Duration::from_secs(1))
            .unwrap();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let never = |_: &Revive| -> std::result::Result<_, String> { panic!("a try") };
        let mut life = life();
        let mut gone = FrontCounters::default();
        life.died(t0);
        let (tell, thread) = lingering();
        let stopping = Stopping {
            thread: Some(thread),
            slots: Vec::new(),
            idle: true,
            since: t0,
            layers: 2,
        };
        life.stopping.push(Stopped {
            stopping,
            hung: false,
            counts: true,
        });
        let hang = HANG.as_millis() as u64;
        assert!(matches!(
            life.turn(at(hang), false, true, &mut gone, never),
            Step::Idle
        ));
        // Past the hang, read before the next turn: not yet.
        assert_eq!((life.state(), gone.hangs), (FrontState::Dead, 0));
        assert!(matches!(
            life.turn(at(hang + 100), false, true, &mut gone, never),
            Step::Idle
        ));
        assert_eq!((life.state(), gone.hangs), (FrontState::Hung, 1));
        assert!(matches!(
            life.turn(at(hang + 200), false, true, &mut gone, never),
            Step::Idle
        ));
        assert_eq!(
            (life.state(), gone.hangs),
            (FrontState::Hung, 1),
            "counted once"
        );
        drop(tell);
        ended(&life.stopping[0].stopping);
        assert!(matches!(
            life.turn(at(hang + 300), false, true, &mut gone, never),
            Step::Idle
        ));
        assert_eq!((life.state(), gone.hangs), (FrontState::Dead, 1));
    }

    /// A front that stops hands back its reader, which ends later, and says when it has.
    #[test]
    fn a_front_that_stops_says_when_its_reader_ended() {
        let linger = Duration::from_millis(300);
        let build = move |reader: Reader| {
            let info = BandInfo {
                checkpoint: Arc::default(),
                layers: 4,
                verified_hashes: 0,
                copies: 0,
                weight_bytes: Vec::new(),
                hand_over: Vec::new(),
            };
            let _ = reader.answers.send(FromReader::Ready(Ok(info)));
            while let Ok(message) = reader.orders.recv() {
                if matches!(message, ToReader::Stop) {
                    std::thread::sleep(linger);
                    return;
                }
            }
        };
        let front = Front::spawn(build, TIMEOUT).expect("ready");
        assert_eq!(front.hang(), HANG);
        let started = Instant::now();
        let mut stopping = front.stop();
        assert!(
            started.elapsed() < linger,
            "stop does not wait for the reader"
        );
        assert!(!stopping.poll());
        while !stopping.poll() {
            assert!(started.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(started.elapsed() >= linger);
        assert!(stopping.poll());
        assert_eq!(stopping.layers(), 4);
    }
}
