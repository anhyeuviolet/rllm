//! Batch-one Qwen4. Share each loaded layer across independent sequences,
//! then drop its weights while retaining the per-sequence cache.
use crate::{
    Result, RuntimeError,
    attention::{AttentionOps, AttentionWeights, DeltaCache, DeviceRope, QsaCache},
    decoder::{DecoderLayer, DecoderOps},
    exec::{AuxBranch, CuEvent, CuGraphExec, PinnedHostBuf, memcpy_dtoh_async, memcpy_htod_async},
    first_token::{SAMPLE_WORDS, TextOps},
    kv::{self, PagedKv, SessionPages},
    kv_format::{BF16, KvFormat},
    loader::{
        CudaLoadBackend, LoadOptions, band_copies, band_manifest, check_verified, load_placement_a,
        read_manifest_and_placement,
    },
    ple::{PleCache, PleOps},
    prompt_image::{ChunkImages, IMAGE_VECTOR_WIDTH, PromptImage, check_images},
    steer::{Steer, SteerOps},
    step::{MAX_ROWS, PLE_STATE, Regime, STEP_BYTES, Step, StepInput},
    weights::{Weight, Weights},
    workspace::{Scratch, Workspace},
};
use cudarc::driver::{CudaContext, CudaStream, CudaView, DevicePtr};
use rllm_checkpoint::{
    fp8::bf16_to_f32,
    manifest::{Identity, Manifest},
    ngram::NgramHistory,
    placement::{Limits, plan_with_paged_kv, plan_with_paged_kv_in},
    ple::PleRowSource,
    qwen4::{LayerType, TextConfig},
};
use rllm_pool::Refusal;
use rllm_text::sampler::{Random, Sampling};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::HashMap,
    path::Path,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

mod band_budget;
mod drafting;
pub mod front;
mod live_replay;
pub mod mtp;
pub mod mtp_round;
mod on_the_way;
mod reuse;
mod room;
pub mod round;
mod window;
pub use band_budget::{BandBudget, CONTEXT_BYTES, DRIVER_BYTES, Fit, RESERVE_BYTES};
pub use drafting::{
    DraftFeed, DraftReport, DraftStats, Governed, GraphCounts, Graphs, KEPT_GRAPHS, KeptBytes, Mix,
    MixTimes, MtpBytes, Stage as DraftStage,
};
pub use front::{
    Backoff, BandInfo, Front, FrontCounters, FrontOptions, FrontState, FrontTurn, HANG, HOLD,
    PassedBy, Piece, PipeProbe, REVIVE_FIRST, REVIVES_PER_HOUR, ReadReport, Reader, ReaderProbe,
    Revive, SEED_MIN_CHUNKS, Stopping, TEND, WARM_UP_TIMEOUT, WARM_UP_TOKENS,
};
#[cfg(any(test, feature = "testing"))]
pub use front::{Poke, SeedPart};
use mtp::{Mtp, MtpSession};
use on_the_way::{OnTheWay, Owner, Slots};
pub use reuse::PrefixStats;
pub use room::{kept_least, most_pages};
use round::Follower;
pub use round::{Drawn, RoundReport};
pub use window::MAX_WINDOW;
use window::WindowHeld;

type Buf = Weight<u16>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    None,
    Last,
    All,
}

/// Tokens per sequence in one default-limit step.
pub const CHUNK: usize = 256;
/// Tokens per sequence in one prefill chunk for generation.
pub const PREFILL_CHUNK: usize = 2048;
const STAGE_IDS_WORDS: usize = PREFILL_CHUNK * 4;
const STAGE_IDS_BYTES: usize = STAGE_IDS_WORDS * size_of::<u32>();
const STAGE_ROPE_WORDS: usize = PREFILL_CHUNK * 128;
const STAGE_ROPE_BYTES: usize = STAGE_ROPE_WORDS * size_of::<u16>();
const VOCAB: usize = 248320;
/// In the error of a model that the free memory of the card is too small for. The server has an
/// exit code for it.
pub const NO_ROOM: &str = "do not fit the card";
/// The same of the memory of the host.
pub const NO_HOST_ROOM: &str = "do not fit the memory of the host";
/// Longest sequence one cache may hold, prompt and answer together: the positions that the model was
/// trained for. No size follows from it. Whoever wants sessions that long asks for them.
pub const MAX_POSITIONS: usize = 1_048_576;
/// Longest sequence of a server, a tool or a test that asks for no other. Memory is planned for it.
pub const DEFAULT_POSITIONS: usize = 262_144;

/// What the fixed workspace, state and KV regions are sized for by default: sequences held at
/// once, tokens per sequence in one forward step, and tokens generated after them.
pub const LIMITS: Limits = Limits {
    batch: 9,
    max_input_tokens: CHUNK as u64,
    max_new_tokens: 128,
};

/// Tokens that `pages` KV pages hold together when every page is full, if [`PREFILL_CHUNK`] tokens
/// take `block` bytes in all KV arrays ([`Model::kv_tokens`]).
pub fn kv_tokens_of(pages: usize, block: usize) -> usize {
    let bytes = pages as u128 * crate::kv::PAGE as u128 * PREFILL_CHUNK as u128;
    bytes.checked_div(block as u128).unwrap_or(0) as usize
}

/// Limits for `batch` sequences of up to `positions` tokens, prompt and answer together.
pub fn limits_for(batch: usize, positions: usize) -> Limits {
    Limits {
        batch: batch as u64,
        max_input_tokens: PREFILL_CHUNK as u64,
        max_new_tokens: positions.saturating_sub(PREFILL_CHUNK).max(1) as u64,
    }
}

struct Layer {
    decoder: DecoderLayer,
    attention: AttentionWeights,
}
impl Layer {
    fn load(weights: &Weights, i: usize) -> Result<Self> {
        Ok(Self {
            decoder: DecoderLayer::load(weights, i)?,
            attention: AttentionWeights::load(weights, i)?,
        })
    }
}
enum State {
    Delta(DeltaCache),
    Qsa(Box<QsaCache>),
}
/// Everything one request carries from step to step. Dropping it returns its memory.
pub struct Session {
    layers: Vec<State>,
    ple: PleCache,
    history: NgramHistory,
    capacity: usize,
    remaining: usize,
    /// Device addresses of the state of every layer, then of the PLE. They never change.
    addresses: Vec<Vec<u64>>,
    /// Never used twice, unlike the addresses.
    serial: u64,
    /// Goes with the session: what [`on_the_way`] keeps of it ends then, also without a close.
    alive: Rc<()>,
    /// Tokens whose upload started ahead of the chunk that reads them.
    staged: Vec<u32>,
    /// In the middle of a prompt that is read in staged chunks: a chunk of it is read, or waited for
    /// a front, and more is left.
    reading: bool,
    /// Set while a call changes the state. A call that fails leaves it set, because part of the
    /// state may already count tokens that the rest does not.
    broken: bool,
    /// Absent when the KV arrays are contiguous and backed from the start.
    pages: Option<Rc<SessionPages>>,
    /// What to restore and to save of the prompt, until it is read. Only with kept prefixes.
    plan: Option<Box<reuse::Plan>>,
    /// The start of the prompt came from host memory.
    restored: bool,
    /// The prompt being read goes through the front: it reads there to its end, or falls back to
    /// this card.
    piped: bool,
    /// The front failed after the next chunk was staged for it: that chunk reads here.
    fell_back: bool,
    /// Why its prompt may not go through a front, if it may not: `Off` or `Between`.
    no_pipe: Option<PassedBy>,
    /// Client prompts wait for a warmed front. The warm-up itself uses a plain session.
    client: bool,
    /// What its last prompt read did.
    report: ReadReport,
    /// What the attached MTP layer has of it. None if there is no such layer, or the session opened
    /// without drafts.
    drafter: Option<MtpSession>,
    /// The images of its prompt, in order ([`Session::set_images`]). Their tokens read their
    /// vectors in place of the embedding, and every token after the first of them has a position
    /// other than its index.
    images: Vec<PromptImage>,
    /// What its next draws have to heed ([`Session::set_steer`]).
    steer: Steer,
}

impl Session {
    /// Tokens read so far.
    pub fn len(&self) -> usize {
        self.capacity - self.remaining
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Lets its prompt go through a front, or not: off, it reads on one card whatever front is
    /// attached (`off` in [`front::PassedBy`]). Set it before the first [`Model::read`].
    pub fn set_pipe(&mut self, on: bool) {
        self.no_pipe = (!on).then_some(PassedBy::Off);
    }
    /// Its prompt is read between two chunks of another one, which may have the front: it reads on
    /// one card and leaves the front to the other (`between` in [`front::PassedBy`]). Set it before
    /// the first [`Model::read`], and see [`Model::reads_between`].
    pub fn set_between(&mut self) {
        self.no_pipe = Some(PassedBy::Between);
    }
    fn owner(&self) -> Owner {
        Owner::new(self.serial, &self.alive)
    }
    /// What [`Model::read`] did with its prompt so far: chunks that went through a front, whether
    /// the prompt fell back to one card, and while probing what the chunks took.
    pub fn read_report(&self) -> &ReadReport {
        &self.report
    }
    /// What every draw from now on heeds, until the next call. With anything in it the session takes
    /// one token a step: a draft would be checked against the logits as they are.
    pub fn set_steer(&mut self, steer: Steer) {
        self.steer = steer;
    }
    /// Gives its prompt `images`, which [`check_images`] must take for the capacity of the session.
    /// Before anything is read. Through a front, the order of each chunk carries the positions and
    /// the vectors of its part of them.
    pub fn set_images(&mut self, images: Vec<PromptImage>) -> Result<()> {
        if !self.is_empty() || self.broken || self.reading || self.restored {
            return Err(RuntimeError::Invalid(
                "images go with a session before it reads anything".into(),
            ));
        }
        check_images(&images, self.capacity).map_err(RuntimeError::Invalid)?;
        self.images = images;
        Ok(())
    }
    pub fn images(&self) -> &[PromptImage] {
        &self.images
    }
    /// The positions (T, H, W) of its tokens `[from, from + n)`.
    fn positions(&self, from: usize, n: usize) -> Vec<[usize; 3]> {
        crate::prompt_image::positions(&self.images, from, n)
    }
    /// Whether other tokens may come next: no call failed before, and no prompt is on its way.
    fn check(&self) -> Result<()> {
        if self.broken || self.reading {
            return Err(RuntimeError::Invalid(
                "the session failed before, or is in the middle of a prompt".into(),
            ));
        }
        if self.plan.as_ref().is_some_and(|plan| plan.hit.is_some()) {
            return Err(RuntimeError::Invalid(
                "the start of the prompt is not restored yet".into(),
            ));
        }
        Ok(())
    }
    /// Counts `n` tokens that a step has written.
    fn advance(&mut self, n: usize) {
        self.remaining -= n;
        for state in &mut self.layers {
            // The reading kernels count for themselves.
            if let State::Qsa(c) = state {
                c.past = self.capacity - self.remaining;
            }
        }
    }
    /// Backs the KV of the next `n` tokens. Must come before the kernels that write them.
    fn grow(&self, n: usize) -> Result<()> {
        match &self.pages {
            Some(pages) => pages.grow(self.len() + n),
            None => Ok(()),
        }
    }
}

/// One session's part of a decode step.
pub struct Feed<'s> {
    pub session: &'s mut Session,
    /// The next tokens of the session, one row each.
    pub tokens: &'s [u32],
    pub sampling: &'s Sampling,
    pub random: &'s mut Random,
}

/// What reading a piece of a prompt led to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    /// So many tokens are read, and more remain. A band of layers, which draws nothing, returns
    /// it after the last chunk as well. Zero after a call that waited for a front until its
    /// deadline: the next call reads that chunk on one card.
    Read(usize),
    /// The prompt is read. This is the first token of the answer.
    Drawn(u32),
}

/// Recorded decode steps kept at once. Each holds driver memory. Beyond this the one that was
/// not used for the longest time goes.
const MAX_GRAPHS: usize = 48;

/// Device buffers that decode steps and prompt uploads keep between calls. They are taken from
/// the workspace before any step is recorded, so no recorded step ever writes over them.
struct Held {
    input: Scratch<u8>,
    samples: Scratch<u32>,
    logits: Scratch<u16>,
    /// By the number of rows and the attention kernels they need. No session is part of it.
    /// Each with the step that last used it, and the memory of the card that went while it was
    /// recorded.
    graphs: HashMap<(usize, Regime), (CuGraphExec, u64, usize)>,
    steps: u64,
    /// Time spent on recording, which is part of the steps that needed it: of all steps, and of
    /// those that keep their rows.
    recording: Duration,
    kept_recording: Duration,
    /// Graphs of plain steps recorded so far, and those that had to go for others or were let go.
    recorded: u64,
    evicted: u64,
    /// The most memory that its graphs held at once, as [`Graphs::most_bytes`].
    most: usize,
    ple: [Scratch<u8>; 2],
    ids: [Scratch<u32>; 2],
    rope: [Scratch<u16>; 2],
}
impl Held {
    fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        use crate::workspace::uninit;
        let ple = || uninit(stream, PREFILL_CHUNK * 2048);
        let ids = || uninit(stream, STAGE_IDS_WORDS);
        let rope = || uninit(stream, STAGE_ROPE_WORDS);
        Ok(Self {
            input: uninit(stream, STEP_BYTES)?,
            samples: uninit(stream, MAX_ROWS * SAMPLE_WORDS)?,
            logits: uninit(stream, MAX_ROWS * VOCAB)?,
            graphs: HashMap::new(),
            steps: 0,
            recording: Duration::ZERO,
            kept_recording: Duration::ZERO,
            recorded: 0,
            evicted: 0,
            most: 0,
            ple: [ple()?, ple()?],
            ids: [ids()?, ids()?],
            rope: [rope()?, rope()?],
        })
    }
}

/// What [`Model::stage`] uploads for a chunk.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StageMode {
    /// Ids, PLE rows and RoPE: the chunk starts at the embedding.
    Full,
    /// RoPE alone: another card reads the layers that need the rest.
    RopeOnly,
}

/// Where a prompt read starts.
enum Start {
    /// At the embedding of the staged ids, before layer 0, with the vectors of the images of the
    /// session over it.
    Embed,
    /// As `Embed`, on a band, with the vectors that the order of the chunk carries: the session of
    /// a band holds no images.
    Band(Arc<ChunkImages>),
    /// Before layer `k`, on the hidden rows that the layers before it gave on another card, whose
    /// order carried this of the images.
    At(usize, Scratch<u16>, Option<Arc<ChunkImages>>),
}

/// A chunk of a prompt on its way to the card.
#[derive(Clone, Copy)]
struct Staged {
    slot: usize,
    tokens: usize,
    ple_bytes: usize,
    mode: StageMode,
}

struct ResidentAccel {
    held: Option<Held>,
    window: Option<WindowHeld>,
    kept: Option<drafting::Kept>,
    /// Why the last step that was to keep its rows was a plain step.
    kept_fault: Option<RuntimeError>,
    #[cfg(test)]
    kept_poke: Option<drafting::KeptPoke>,
    /// The chunks staged ahead, by the staging buffers that hold them.
    staged: Slots<Staged>,
    aux_branch: AuxBranch,
    ple_copy_stream: Arc<CudaStream>,
    ple_uploaded: [CuEvent; 2],
    ple_consumed: [CuEvent; 2],
    ple_pinned: [PinnedHostBuf; 2],
    stage_pinned: [PinnedHostBuf; 2],
    /// The PLE rows of a chunk staged with its RoPE alone, by slot: what the history gave for it,
    /// for the case that it has to read on this card after all.
    ple_rows: [Vec<u64>; 2],
    h_step_in: PinnedHostBuf,
    h_sample_out: PinnedHostBuf,
    /// [`Model::keep_read_logits`], and the logits of the last chunk of the last prompt read.
    keep_read_logits: bool,
    read_logits: Option<Vec<u16>>,
}

impl ResidentAccel {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let aux_branch = AuxBranch::new(ctx)?;
        let ple_copy_stream = ctx.new_stream()?;
        let ple_uploaded = [CuEvent::new(ctx)?, CuEvent::new(ctx)?];
        let ple_consumed = [CuEvent::new(ctx)?, CuEvent::new(ctx)?];
        let ple_pinned = [
            PinnedHostBuf::new(ctx, PREFILL_CHUNK * 2048)?,
            PinnedHostBuf::new(ctx, PREFILL_CHUNK * 2048)?,
        ];
        let stage_pinned = [
            PinnedHostBuf::new(ctx, STAGE_IDS_BYTES + STAGE_ROPE_BYTES)?,
            PinnedHostBuf::new(ctx, STAGE_IDS_BYTES + STAGE_ROPE_BYTES)?,
        ];
        let h_step_in = PinnedHostBuf::new(ctx, STEP_BYTES)?;
        let h_sample_out = PinnedHostBuf::new(ctx, MAX_ROWS * SAMPLE_WORDS * size_of::<u32>())?;
        Ok(Self {
            held: None,
            window: None,
            kept: None,
            kept_fault: None,
            #[cfg(test)]
            kept_poke: None,
            staged: Slots::new(),
            aux_branch,
            ple_copy_stream,
            ple_uploaded,
            ple_consumed,
            ple_pinned,
            stage_pinned,
            ple_rows: [Vec::new(), Vec::new()],
            h_step_in,
            h_sample_out,
            keep_read_logits: false,
            read_logits: None,
        })
    }
}

/// The KV page pool of a resident model.
#[derive(Debug, Clone, Copy, Default)]
pub struct KvOptions {
    /// Pages of 2 MiB shared by all sessions. By default as many as every session needs to reach
    /// the limits, or as the card has room for.
    pub pages: Option<usize>,
    /// How keys and values lie in them.
    pub format: &'static KvFormat,
    /// Bytes of the workspace of the running step. By default as many as the logits of every row of
    /// a chunk need ([`Model::forward`] and [`Model::forward_all`], which no server calls); see
    /// [`WORKSPACE_LEAST`] for a model without those.
    pub workspace: Option<u64>,
}

/// The least that a server may take for [`KvOptions::workspace`]. What a step takes grows with the
/// context, most of all by the scores of the index. The most that any run had taken when this was
/// set was 297 MiB (up to 262,144 tokens, four sessions, the MTP layer). For longer contexts see
/// [`workspace_least`].
pub const WORKSPACE_LEAST: u64 = 384 << 20;

/// [`WORKSPACE_LEAST`] for a server of contexts of up to `positions` tokens: more by what the scores
/// of the index take beyond those of [`DEFAULT_POSITIONS`], the only part that grows with a context.
pub fn workspace_least(positions: usize) -> u64 {
    let scores = |positions| crate::attention::score_bytes(positions) as u64;
    WORKSPACE_LEAST + scores(positions).saturating_sub(scores(DEFAULT_POSITIONS))
}

/// The KV pages of 2 MiB that one session of so many tokens takes, for the model whose `config.json`
/// is in `checkpoint`. No card is asked, and nothing is loaded.
pub fn session_pages(
    checkpoint: &Path,
    format: &KvFormat,
) -> Result<impl Fn(usize) -> usize + use<>> {
    let config = std::fs::read(checkpoint.join("config.json"))?;
    let config = rllm_checkpoint::qwen4::Config::parse(&config)?;
    let layout = kv::layout(&config.text_config, MAX_POSITIONS as u64, format)?;
    Ok(move |tokens| layout.pages(tokens as u64))
}

/// What the default number of KV pages leaves free on the card, beside the 1,536 MiB that
/// `measure_topology` sets aside. The context, the kernels, the recorded graphs and the buffers
/// of the streams take memory that the plan does not know of. On the RTX PRO 5000 that was the peak
/// of nvidia-smi without `POOL tier=0 committed` and without the mapped KV, in MiB:
/// 43,632 - 37,592 - 5,180 = 860 with one session, and 46,738 - 38,908 - 7,120 = 710 with four.
const KV_SPARE: u64 = 768 << 20;

/// KV pages to take when nobody says how many. `free` is what the plan leaves without them, and
/// more than `full` would never be used.
fn default_pages(free: u64, page: u64, full: usize) -> usize {
    let room = free.saturating_sub(KV_SPARE) / page;
    full.min(usize::try_from(room).unwrap_or(usize::MAX))
}

/// What a prompt read measured of one chunk while [`Model::probe`] was on.
#[derive(Debug, Clone)]
pub struct ChunkProbe {
    pub tokens: usize,
    /// From the start of the chunk to the cut, both streams idle at either end. Without a cut,
    /// to the end of the layers.
    pub front: Duration,
    /// From the cut to the end of the layers, both streams idle at either end.
    pub back: Duration,
    /// SHA-256 of the hidden rows at the cut.
    pub cut: String,
}

/// Refuses a band of layers that a second card could not read on its own: layer 0 and the PLE
/// layer belong to it, and the last layer does not.
pub fn check_band(k: usize) -> Result<()> {
    if !(2..40).contains(&k) {
        return Err(RuntimeError::Invalid(format!(
            "a band holds layers 0..k with 2 <= k < 40, not k = {k}"
        )));
    }
    Ok(())
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// When both streams of a prompt read have done all they were given.
fn idle(stream: &CudaStream, accel: &ResidentAccel) -> Result<Instant> {
    stream.synchronize()?;
    accel.aux_branch.stream.synchronize()?;
    Ok(Instant::now())
}

/// The KV arrays of `t`. None when it has no QSA layer, as a band before layer 3.
fn kv_layout(
    t: &TextConfig,
    positions: u64,
    format: &KvFormat,
) -> Result<Option<rllm_pool::KvLayout>> {
    if !t.layer_types.contains(&LayerType::FullAttention) {
        return Ok(None);
    }
    kv::layout(t, positions, format).map(Some)
}

/// What turns the hidden rows after the last layer into logits: the final norm, the final mixer and
/// `lm_head`. A band of layers has none.
struct Head {
    norm: Buf,
    down: Buf,
    up: Buf,
    lm_head: Buf,
}

const NO_HEAD: &str = "a band of layers has no head: it reads a prompt and draws no token";

impl Head {
    /// The head of a model, or the error that a band gives. A field apart from the ops, which
    /// borrow the model mutably.
    fn of(head: &Option<Head>) -> Result<&Head> {
        head.as_ref()
            .ok_or_else(|| RuntimeError::Invalid(NO_HEAD.into()))
    }
}

/// The full checkpoint, before the loader cuts a band to its first layers.
#[derive(Debug, Default, PartialEq, Eq)]
struct Checkpoint {
    dir: std::path::PathBuf,
    manifest: String,
    headers: [u8; 32],
    shards: Vec<(String, u64, std::time::SystemTime)>,
}

impl Checkpoint {
    fn read(dir: &Path, headers: &Manifest, manifest: &str) -> Result<Self> {
        let mut shards = Vec::new();
        for file in &headers.files {
            let meta = std::fs::metadata(dir.join(&file.file))?;
            shards.push((file.file.clone(), meta.len(), meta.modified()?));
        }
        Ok(Self {
            dir: std::path::absolute(dir)?,
            // The loader checked the config hash in this manifest against config.json.
            manifest: manifest.into(),
            headers: Sha256::digest(serde_json::to_vec(headers)?).into(),
            shards,
        })
    }

    fn check(&self, band: &Self) -> Result<()> {
        let what = if self.dir != band.dir {
            "checkpoint directory"
        } else if self.manifest != band.manifest {
            "saved manifest or config hash"
        } else if self.headers != band.headers {
            "checkpoint headers"
        } else if self.shards != band.shards {
            "checkpoint shard length or modification time"
        } else {
            return Ok(());
        };
        Err(RuntimeError::Invalid(format!(
            "the band's {what} differs from the main model's"
        )))
    }

    fn unchanged(&self) -> Result<()> {
        for (file, bytes, modified) in &self.shards {
            let meta = std::fs::metadata(self.dir.join(file))?;
            if (meta.len(), meta.modified()?) != (*bytes, *modified) {
                return Err(RuntimeError::Invalid(format!(
                    "checkpoint shard {file} changed during loading"
                )));
            }
        }
        Ok(())
    }
}

pub struct Model<'a> {
    checkpoint: Arc<Checkpoint>,
    kv: Option<Rc<PagedKv>>,
    accel: Option<ResidentAccel>,
    /// Absent unless [`Model::keep_prefixes`] was called.
    reuse: Option<reuse::Reuse>,
    dir: &'a Path,
    manifest: Manifest,
    stream: Arc<CudaStream>,
    text: TextOps,
    decoder: DecoderOps,
    attention: AttentionOps,
    ple: PleOps,
    pool: Weights,
    workspace: Workspace,
    resident: Vec<Layer>,
    embed: Buf,
    /// None for a band of layers.
    head: Option<Head>,
    eps: f32,
    ple_raw: Vec<u8>,
    /// The layer that a prompt read does not prepare from the layer before it, or 0. A chunk that
    /// changes cards between two layers arrives there as hidden rows only, as it arrives at the PLE
    /// layer today.
    cut: usize,
    /// What prompt reads measured so far, while measuring. It waits for the card twice a chunk.
    probe: Option<Vec<ChunkProbe>>,
    /// Reads layers `0..k` of long prompts on another card, once attached.
    front: Option<Front>,
    /// What the fronts that went counted, added up. Some from the first front attached on.
    front_gone: Option<FrontCounters>,
    /// How a dead front comes back, once [`Model::keep_front_alive`] was called.
    front_life: Option<Box<front::FrontLife>>,
    /// The sessions whose prompts are on their way: read in part, by [`Model::read`].
    on_the_way: OnTheWay,
    /// The next band that [`Model::tend_front`] loads fails ([`Model::fail_next_front_load`]).
    front_fail_next: bool,
    #[cfg(any(test, feature = "testing"))]
    front_maker: Option<front::Maker>,
    /// What the last prompt read did.
    report: ReadReport,
    /// Once attached, behind every session that wants drafts.
    mtp: Option<Mtp>,
    draft_stats: RefCell<DraftStats>,
    /// What the last round took.
    round_report: RoundReport,
    /// The share of [`crate::governor::READ_SHARE`] that the governor of every MTP layer that is
    /// attached goes by, as [`Model::set_read_share`] set it, also before the layer came.
    read_share: f32,
    /// How long the last read waited for the second card to hand its chunk over. The main card had
    /// nothing to do meanwhile, so a round before it could have taken as much longer for free.
    band_wait: Duration,
    /// The kernels of draws with a [`Steer`], made by [`Model::prepare_steer`] or at the first one.
    steer: std::cell::OnceCell<SteerOps>,
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        // Its thread stops first, before the rest of the model goes (rule 7 of `front`).
        drop(self.front.take());
        // And the fronts that were told to stop, or loaded to come back.
        drop(self.front_life.take());
        if let Some(accel) = &mut self.accel {
            let _ = accel.aux_branch.stream.synchronize();
            let _ = accel.ple_copy_stream.synchronize();
            accel.held = None;
            accel.window = None;
            accel.kept = None;
        }
        self.mtp = None;
        #[cfg(feature = "profile-live")]
        crate::profile_live::clear();
    }
}

impl<'a> Model<'a> {
    pub fn load(dir: &'a Path, manifest_dir: &Path) -> Result<Self> {
        Self::open(dir, manifest_dir, false, LIMITS)
    }
    /// `resident` keeps every layer on the card. Otherwise layers stream through in windows.
    pub fn open(
        dir: &'a Path,
        manifest_dir: &Path,
        resident: bool,
        limits: Limits,
    ) -> Result<Self> {
        Self::open_with_kv(dir, manifest_dir, resident, limits, KvOptions::default())
    }
    /// As `open`. Only a resident model keeps its KV in pages.
    pub fn open_with_kv(
        dir: &'a Path,
        manifest_dir: &Path,
        resident: bool,
        limits: Limits,
        options: KvOptions,
    ) -> Result<Self> {
        Self::open_layers(dir, manifest_dir, resident, limits, options, None, None)
    }
    /// As `open_with_kv`, on the card of `ctx` instead of the primary context of card 0. The thread
    /// that calls it binds `ctx`, and must be the only one that uses the model and `ctx`. The model
    /// turns event tracking of `ctx` off: its streams wait for each other only when told to.
    pub fn open_on(
        ctx: Arc<CudaContext>,
        dir: &'a Path,
        manifest_dir: &Path,
        resident: bool,
        limits: Limits,
        options: KvOptions,
    ) -> Result<Self> {
        Self::open_layers(
            dir,
            manifest_dir,
            resident,
            limits,
            options,
            None,
            Some(ctx),
        )
    }
    /// A resident model of layers `0..k` alone, for the card that would read them ahead of the main
    /// one. Its sessions hold those layers. It has no final norm, final mixer or `lm_head`: a
    /// prompt read ends after its layers, the last chunk too returns [`Progress::Read`], and
    /// nothing is drawn. Every copy of its weights is read back and matched, as those of the whole
    /// model are.
    pub fn open_front(
        dir: &'a Path,
        manifest_dir: &Path,
        k: usize,
        limits: Limits,
        options: KvOptions,
    ) -> Result<Self> {
        Self::open_layers(dir, manifest_dir, true, limits, options, Some(k), None)
    }
    /// As `open_front`, on the card of `ctx`, as `open_on` says.
    pub fn open_front_on(
        ctx: Arc<CudaContext>,
        dir: &'a Path,
        manifest_dir: &Path,
        k: usize,
        limits: Limits,
        options: KvOptions,
    ) -> Result<Self> {
        Self::open_layers(dir, manifest_dir, true, limits, options, Some(k), Some(ctx))
    }
    /// Without `ctx`, on the primary context of card 0.
    fn open_layers(
        dir: &'a Path,
        manifest_dir: &Path,
        resident: bool,
        limits: Limits,
        options: KvOptions,
        band: Option<usize>,
        ctx: Option<Arc<CudaContext>>,
    ) -> Result<Self> {
        if let Some(k) = band {
            check_band(k)?;
        }
        let started = std::time::Instant::now();
        let (saved, placement) = read_manifest_and_placement(manifest_dir)?;
        let (cfg, manifest) = Manifest::read(dir, Identity::default())?;
        let t = &cfg.text_config;
        if placement.plan != "A"
            || serde_json::to_vec(&saved.tensors)? != serde_json::to_vec(&manifest.tensors)?
            || saved
                .files
                .iter()
                .find(|f| f.file == "config.json")
                .and_then(|f| f.sha256.as_ref())
                != Some(&rllm_checkpoint::manifest::sha256(
                    &dir.join("config.json"),
                )?)
            || t.num_hidden_layers != 40
            || t.hc_count != 4
            || t.vocab_size != VOCAB as u64
            || cfg.ple_layer() != 1
        {
            return Err(RuntimeError::Invalid(
                "expected matching Qwen4 manifest and placement A".into(),
            ));
        }
        let checkpoint = Arc::new(Checkpoint::read(
            dir,
            &manifest,
            &placement.manifest_sha256,
        )?);
        // A band passes the checks of the whole model first, then forgets the layers after it.
        let (cfg, manifest, sha, copies) = match band {
            None => (cfg, manifest, placement.manifest_sha256.clone(), 62332),
            Some(k) => {
                let band = band_manifest(&manifest, k)?;
                let sha = format!("{:x}", Sha256::digest(serde_json::to_vec(&band)?));
                let copies = band_copies(&band);
                (band.config.clone(), band, sha, copies)
            }
        };
        let t = &cfg.text_config;
        let ctx = match ctx {
            Some(ctx) => ctx,
            None => CudaContext::new(0)?,
        };
        rllm_cuda::context::bind(&ctx)?;
        // SAFETY: `load_placement_a` synchronizes its loader stream before returning and `Pool::drop`
        // synchronizes `self.stream` before freeing slabs; all model ops share the single `self.stream`.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let accel = if resident && cfg!(not(feature = "profile")) {
            Some(ResidentAccel::new(&ctx)?)
        } else {
            None
        };
        let text = TextOps::new(stream.clone())?;
        let decoder = DecoderOps::new(stream.clone(), t)?;
        let format = options.format;
        if !resident && format != &BF16 {
            return Err(RuntimeError::Invalid(format!(
                "only a resident model keeps keys and values in {format}"
            )));
        }
        let layout = kv_layout(t, limits.positions(), format)?;
        let beside = layout.as_ref().map_or(Ok(0), |l| kv::beside(l, format))?;
        let attention = AttentionOps::with_kv(stream.clone(), t, format, beside)?;
        let mut kv = None;
        let pool = if resident {
            let mut topology = rllm_cuda::measure_topology(&ctx)
                .map_err(|e| RuntimeError::Invalid(e.to_string()))?;
            let sessions = limits.batch as usize;
            let plan = |topology: &_| {
                let sha = sha.clone();
                plan_with_paged_kv_in(&cfg, &manifest, sha, limits, topology, options.workspace)
            };
            let pages = match (&layout, options.pages) {
                (None, _) => 0,
                (Some(_), Some(pages)) => pages,
                (Some(layout), None) => {
                    let plan = plan(&topology)?;
                    let free = plan.chosen().map_or(0, |l| l.tiers[0].free_bytes);
                    let full = sessions * layout.pages(limits.positions());
                    default_pages(free, layout.page_bytes(), full)
                }
            };
            let page_bytes = layout.as_ref().map_or(0, |l| l.page_bytes());
            topology.tiers[0].headroom_bytes += pages as u64 * page_bytes;
            let plan = plan(&topology)?;
            if plan.chosen().is_none() {
                let why = room::short_of(&plan.layouts, pages);
                return Err(RuntimeError::Invalid(why));
            }
            // Before the weights, so that a card without room fails at once.
            if let Some(layout) = layout {
                kv = Some(PagedKv::new(&stream, format, layout, sessions, pages)?);
            }
            let loaded = load_placement_a(
                dir,
                manifest.clone(),
                plan,
                &topology,
                CudaLoadBackend::new(ctx.clone())?,
                LoadOptions {
                    verify_readback_hashes: true,
                    max_layers: None,
                },
            )?;
            check_verified(&loaded, copies)?;
            if let Some(k) = band {
                println!(
                    "BAND layers={k} hashes={} copies={copies}",
                    loaded.summary.verified_hashes
                );
            }
            println!(
                "RESIDENT hashes={} bytes={} load_seconds={:.3}",
                loaded.summary.verified_hashes,
                loaded.summary.bytes_loaded,
                started.elapsed().as_secs_f64()
            );
            for region in &loaded.placement.regions {
                println!("REGION {} {}", region.name, region.bytes);
            }
            for stat in loaded.pool.stats() {
                println!(
                    "POOL tier={} committed={}",
                    stat.tier_id.0, stat.committed_bytes
                );
            }
            Weights::new(loaded, stream.clone())?
        } else {
            Weights::window_with_limits(dir, &manifest, &stream, 0..2, limits)?
        };
        let workspace = Workspace::new(&pool)?;
        let mut layers = Vec::new();
        if resident {
            for i in 0..t.num_hidden_layers {
                layers.push(Layer::load(&pool, i)?);
            }
        }
        let weight = |name: &str| pool.bf16(name);
        let mixer = |name: &str| {
            weight(&format!(
                "model.language_model.hyper_connection_mixer.{name}.weight"
            ))
        };
        let head = match band {
            Some(_) => None,
            None => Some(Head {
                norm: mixer("hc_norm")?,
                down: mixer("input_mix_weight_down")?,
                up: mixer("input_mix_weight_up")?,
                lm_head: weight("lm_head.weight")?,
            }),
        };
        checkpoint.unchanged()?;
        Ok(Self {
            checkpoint,
            kv,
            accel,
            reuse: None,
            dir,
            eps: t
                .rms_norm_eps
                .ok_or_else(|| RuntimeError::Invalid("missing epsilon".into()))?,
            embed: weight("model.language_model.embed_tokens.weight")?,
            head,
            text,
            decoder,
            attention,
            workspace,
            resident: layers,
            ple: PleOps::load(&pool)?,
            pool,
            stream,
            manifest,
            ple_raw: Vec::new(),
            cut: 0,
            probe: None,
            front: None,
            front_gone: None,
            front_life: None,
            on_the_way: OnTheWay::default(),
            front_fail_next: false,
            #[cfg(any(test, feature = "testing"))]
            front_maker: None,
            report: ReadReport::default(),
            mtp: None,
            draft_stats: RefCell::default(),
            round_report: RoundReport::default(),
            read_share: crate::governor::READ_SHARE,
            band_wait: Duration::ZERO,
            steer: std::cell::OnceCell::new(),
        })
    }

    /// Makes the kernels that draws with a [`Steer`] take, so that the first of them does not wait
    /// for the compiler. Call it once everything else has its memory: nothing before it changes.
    pub fn prepare_steer(&self) -> Result<()> {
        self.steer_ops().map(|_| ())
    }

    fn steer_ops(&self) -> Result<&SteerOps> {
        if let Some(ops) = self.steer.get() {
            return Ok(ops);
        }
        let ops = SteerOps::new(self.stream.clone())?;
        Ok(self.steer.get_or_init(|| ops))
    }

    /// Draws after one row of logits, as `steer` says if it says anything.
    fn draw_row(
        &self,
        logits: CudaView<'_, u16>,
        steer: &Steer,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        if steer.is_none() {
            return self.text.sample_row(logits, sampling, random);
        }
        let ops = self.steer_ops()?;
        ops.draw(&self.text, logits, steer, sampling, random)
    }

    /// Makes prompt reads end layer `cut - 1` without preparing layer `cut`, as a read that changes
    /// cards there would. 0, the default, cuts nowhere. The bits are the same either way.
    pub fn set_cut(&mut self, cut: usize) -> Result<()> {
        if cut >= self.manifest.config.text_config.num_hidden_layers {
            return Err(RuntimeError::Invalid(format!("no cut before layer {cut}")));
        }
        self.cut = cut;
        Ok(())
    }
    /// Measures every chunk of the prompt reads that follow, at the price of waiting for the card
    /// at the start, at the cut and at the end of each. Turning it off drops what was measured.
    pub fn probe(&mut self, on: bool) {
        self.probe = on.then(Vec::new);
    }
    /// What the reads measured since the last call.
    pub fn take_probe(&mut self) -> Vec<ChunkProbe> {
        self.probe.as_mut().map(std::mem::take).unwrap_or_default()
    }
    /// Waits until the card has done all it was given.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        if let Some(accel) = &self.accel {
            accel.aux_branch.stream.synchronize()?;
        }
        Ok(())
    }
    /// Weight copies that were read back and matched when the model was loaded.
    pub fn verified_hashes(&self) -> usize {
        self.pool.loaded().summary.verified_hashes
    }
    /// Bytes of weights on the card: `layers` for all that belong to a layer, then those of no
    /// layer by role. Each with the number of copies.
    pub fn weight_bytes(&self) -> Vec<(String, usize, u64)> {
        let loaded = self.pool.loaded();
        let tensors = &loaded.manifest.tensors;
        let entries: HashMap<_, _> = tensors.iter().map(|e| (e.name.as_str(), e)).collect();
        let mut groups: Vec<(String, usize, u64)> = Vec::new();
        for copy in &loaded.placement.copies {
            let group = match entries.get(copy.tensor.as_str()) {
                Some(e) if e.layer.is_some() => "layers".into(),
                Some(e) => serde_json::to_value(e.role)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_else(|| format!("{:?}", e.role)),
                None => "unknown".into(),
            };
            match groups.iter_mut().find(|g| g.0 == group) {
                Some(g) => (g.1, g.2) = (g.1 + 1, g.2 + copy.bytes),
                None => groups.push((group, 1, copy.bytes)),
            }
        }
        groups
    }

    /// High-water marks of workspace, recurrent state and KV. The KV counts whole mapped pages.
    pub fn peak_bytes(&self) -> [usize; 3] {
        let mut peak = self.workspace.peak_bytes();
        peak[2] += self.kv.as_ref().map_or(0, |kv| kv.peak_bytes());
        peak
    }
    /// Fill each KV page with a pattern before a session gets it. For tests.
    pub fn poison_kv(&self, pattern: Option<u32>) {
        let mtp = self.mtp.as_ref().map(|mtp| &mtp.kv);
        for kv in self.kv.iter().chain(mtp) {
            kv.poison(pattern);
        }
    }
    /// KV pages mapped now, set aside now, mapped at most so far, and in total.
    pub fn kv_pages(&self) -> [usize; 4] {
        self.kv.as_ref().map_or([0; 4], |kv| kv.pages())
    }
    /// Gives KV pages back to the card until there are `pages`: no fewer than sessions have set
    /// aside, no more than now. An MTP layer that is attached keeps the pages it has.
    pub fn shrink_kv(&self, pages: usize) -> Result<()> {
        match &self.kv {
            Some(kv) => kv.shrink(pages),
            None => Err(RuntimeError::Invalid(
                "the KV of this model is not paged".into(),
            )),
        }
    }
    /// Bytes of [`PREFILL_CHUNK`] tokens in each KV array. Every array has pages of its own.
    pub fn kv_blocks(&self) -> Vec<usize> {
        let kv = self.kv.as_ref();
        kv.and_then(|kv| kv.block_bytes(PREFILL_CHUNK as u64))
            .unwrap_or_default()
    }
    /// Tokens that all KV pages hold together when every page is full. Sessions hold less: each
    /// has pages that are not.
    pub fn kv_tokens(&self) -> usize {
        kv_tokens_of(self.kv_pages()[3], self.kv_blocks().iter().sum())
    }
    /// Time spent so far on recording decode steps. A step of a new shape is recorded first.
    pub fn recording(&self) -> Duration {
        let held = self.accel.as_ref().and_then(|a| a.held.as_ref());
        let plain = held.map_or(Duration::ZERO, |held| held.recording);
        let window = self
            .accel
            .as_ref()
            .and_then(|a| a.window.as_ref())
            .map_or(Duration::ZERO, |window| window.recording);
        plain + window
    }
    /// Time spent so far on the windows of [`Model::step_window`], the draws after them and the
    /// commits.
    pub fn window_times(&self) -> [Duration; 3] {
        let window = self.accel.as_ref().and_then(|a| a.window.as_ref());
        window.map_or([Duration::ZERO; 3], |window| window.times)
    }
    /// Memory of the card, and what is free of it now, for this and all other programs.
    pub fn card_bytes(&self) -> Result<usize> {
        Ok(self.stream.context().mem_get_info()?.1)
    }
    pub fn free_bytes(&self) -> Result<usize> {
        Ok(self.stream.context().mem_get_info()?.0)
    }
    /// Whether a session of up to `capacity` tokens could open now, with its part of an attached MTP
    /// layer. What one opens with is set aside for it, so it never runs out of pages later.
    pub fn room(&self, capacity: usize) -> std::result::Result<(), Refusal> {
        self.room_for(capacity, true)
    }
    /// How many sessions of up to so many tokens, from the first on, could be open together beside
    /// those that are open now.
    pub fn fit(&self, capacities: &[usize]) -> usize {
        let all = capacities.len();
        self.kv.as_ref().map_or(all, |kv| kv.fit(capacities))
    }
    /// SHA-256 of the state of a session: recurrent state, KV and n-gram history as far as they
    /// were written. Equal digests mean the sessions continue alike, bit for bit.
    pub fn digest(&self, session: &Session) -> Result<String> {
        let mut hash = self.layers_hash(session, session.layers.len())?;
        hash.update(format!("{:?}", session.history));
        Ok(hex(&hash.finalize()))
    }
    /// As `digest`, over the length, layers `0..k` and the PLE history only. A model of those
    /// layers alone and the whole model give the same one when the band reads alike in both.
    pub fn band_digest(&self, session: &Session, k: usize) -> Result<String> {
        if k == 0 || k > session.layers.len() {
            return Err(RuntimeError::Invalid(format!("no band of {k} layers")));
        }
        Ok(hex(&self.layers_hash(session, k)?.finalize()))
    }
    fn layers_hash(&self, session: &Session, k: usize) -> Result<Sha256> {
        let mut hash = Sha256::new();
        hash.update((session.len() as u64).to_le_bytes());
        for state in &session.layers[..k] {
            match state {
                State::Delta(c) => c.digest(&self.stream, &mut hash)?,
                State::Qsa(c) => c.digest(&self.stream, &mut hash)?,
            }
        }
        crate::kv::digest(&self.stream, &session.ple.history, &mut hash)?;
        Ok(hash)
    }
    /// What `digest` covers, as numbers: one array per layer and kind, named `LL.kind`. The
    /// n-gram history of the host is left out. For checks, it copies everything to the host.
    pub fn state(&self, session: &Session) -> Result<Vec<(String, Vec<f32>)>> {
        let floats = |bytes: Vec<u8>| -> Vec<f32> {
            let words = bytes.as_chunks::<2>().0.iter();
            words.map(|&b| bf16_to_f32(u16::from_ne_bytes(b))).collect()
        };
        let mut out = Vec::new();
        for (i, state) in session.layers.iter().enumerate() {
            let mut put = |kind: &str, x: Vec<f32>| out.push((format!("{i:02}.{kind}"), x));
            match state {
                State::Delta(c) => {
                    put("conv", floats(crate::kv::bytes(&self.stream, &c.conv)?));
                    let bytes = crate::kv::bytes(&self.stream, &c.state)?;
                    let words = bytes.as_chunks::<4>().0.iter();
                    put("delta", words.map(|&b| f32::from_ne_bytes(b)).collect());
                }
                State::Qsa(c) => {
                    // Only what is written. The pages after it may not be there.
                    for (kind, array) in [("keys", kv::KEYS), ("values", kv::VALUES)] {
                        let x = c.read(&self.stream, array, c.past)?;
                        put(kind, x.into_iter().map(bf16_to_f32).collect());
                    }
                    let index = c.compressed.slice(..c.past.div_ceil(4) * 128);
                    put("index", floats(kv::bytes(&self.stream, &index)?));
                    put("tail", floats(crate::kv::bytes(&self.stream, &c.tail)?));
                }
            }
        }
        let history = crate::kv::bytes(&self.stream, &session.ple.history)?;
        out.push(("ple.history".into(), floats(history)));
        Ok(out)
    }
    /// From now on, `keep`: the BF16 logits that draw the first token after a prompt are kept, for
    /// checks ([`Model::read_logits`]).
    pub fn keep_read_logits(&mut self, keep: bool) {
        if let Some(accel) = &mut self.accel {
            (accel.keep_read_logits, accel.read_logits) = (keep, None);
        }
    }
    /// The logits that drew the token of the last call of `read`, if it drew one and they were
    /// kept.
    pub fn read_logits(&self) -> Result<Vec<u16>> {
        let kept = self.accel.as_ref().and_then(|a| a.read_logits.clone());
        kept.ok_or_else(|| RuntimeError::Invalid("no logits of a prompt are kept".into()))
    }
    /// The BF16 logits after one row of the last decode step. For checks.
    pub fn step_logits(&self, row: usize) -> Result<Vec<u16>> {
        let held = self.accel.as_ref().and_then(|a| a.held.as_ref());
        let held = held.filter(|held| held.steps > 0 && row < MAX_ROWS);
        let held = held.ok_or_else(|| RuntimeError::Invalid(format!("no step had row {row}")))?;
        let logits = held.logits.slice(row * VOCAB..(row + 1) * VOCAB);
        Ok(self.stream.clone_dtoh(&logits)?)
    }
    /// The hidden rows after the last layer that the last window left, 8,192 words each: the rows
    /// of its feeds in their order, without the feeds that were refused. The next window writes
    /// over them.
    pub(crate) fn window_hidden(&self) -> Result<CudaView<'_, u16>> {
        let held = self
            .accel
            .as_ref()
            .and_then(|a| a.window.as_ref())
            .filter(|window| window.steps > 0)
            .ok_or_else(|| RuntimeError::Invalid("no window has run".into()))?;
        Ok(held.hidden.slice(..))
    }

    /// Opens a session for up to `capacity` tokens, prompt and answer together. An attached MTP
    /// layer is behind it.
    pub fn session(&self, capacity: usize) -> Result<Session> {
        self.session_for(capacity, true)
    }

    /// As `session`, whatever is attached: without the MTP layer.
    fn bare_session(&self, capacity: usize) -> Result<Session> {
        let pages = match &self.kv {
            Some(kv) => Some(kv.open(capacity)?),
            None => None,
        };
        let _guard = self.workspace.enter();
        let t = &self.manifest.config.text_config;
        let mut layers = Vec::new();
        let mut full = 0;
        for kind in &t.layer_types {
            layers.push(match (kind, &pages) {
                (LayerType::LinearAttention, _) => State::Delta(self.attention.delta_cache()?),
                (LayerType::FullAttention, None) => {
                    State::Qsa(Box::new(self.attention.qsa_cache(capacity)?))
                }
                (LayerType::FullAttention, Some(pages)) => {
                    full += 1;
                    let cache = self.attention.qsa_cache_paged(capacity, full - 1, pages)?;
                    State::Qsa(Box::new(cache))
                }
            });
        }
        let ple = self.ple.cache()?;
        let mut addresses: Vec<Vec<u64>> = layers
            .iter()
            .map(|state| match state {
                State::Delta(c) => c.pointers(&self.stream).to_vec(),
                State::Qsa(c) => c.pointers(&self.stream).to_vec(),
            })
            .collect();
        // A step finds the PLE state at `PLE_STATE`. A band of layers has fewer and never decodes.
        debug_assert_eq!(addresses.len(), t.num_hidden_layers);
        addresses.push(vec![ple.history.device_ptr(&self.stream).0]);
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        Ok(Session {
            layers,
            ple,
            addresses,
            serial: SERIAL.fetch_add(1, Ordering::Relaxed),
            alive: Rc::new(()),
            staged: Vec::new(),
            reading: false,
            broken: false,
            pages,
            plan: None,
            restored: false,
            piped: false,
            fell_back: false,
            no_pipe: None,
            client: false,
            report: ReadReport::default(),
            drafter: None,
            images: Vec::new(),
            steer: Steer::default(),
            capacity,
            history: NgramHistory::from_table(
                1,
                &self.manifest.ple_table,
                t.eos_token_id_or_default(),
            )?,
            remaining: capacity,
        })
    }

    /// Advance `caches` over a prefill chunk without computing final logits.
    pub fn prefill(&mut self, tokens: &[Vec<i64>], caches: &mut [Session]) -> Result<()> {
        self.run(tokens, caches, None, OutputMode::None).map(|_| ())
    }

    /// Process one chunk per sequence. On error discard all partially updated caches.
    /// The optional observer receives BF16 layer outputs for diagnostics only.
    pub fn forward(
        &mut self,
        tokens: &[Vec<i64>],
        caches: &mut [Session],
        observe: Option<&mut Observer<'_>>,
    ) -> Result<Vec<Vec<u16>>> {
        self.run(tokens, caches, observe, OutputMode::Last)
    }

    /// As `forward`, but returns the logits of every position, one after the other.
    pub fn forward_all(
        &mut self,
        tokens: &[Vec<i64>],
        caches: &mut [Session],
    ) -> Result<Vec<Vec<u16>>> {
        self.run(tokens, caches, None, OutputMode::All)
    }

    /// Reads a prompt of any length and draws the first token of the answer.
    pub fn prefill_and_draw(
        &mut self,
        prompt: &[u32],
        session: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        // A band would read the whole prompt and then have nothing to draw with.
        Head::of(&self.head)?;
        let mut rest = prompt;
        loop {
            match self.read(rest, session, sampling, random)? {
                Progress::Drawn(id) => return Ok(id),
                Progress::Read(n) => rest = &rest[n..],
            }
        }
    }

    /// Reads the next chunk of a prompt. `rest` is all that the session has not read yet, so the
    /// upload of the chunk after it can start at once. Between two chunks may come steps of other
    /// sessions, and the reading of one other prompt ([`Model::reads_between`]), which changes no bit
    /// of either. With a front attached the other has to keep off it ([`Session::set_between`]).
    /// Otherwise it takes the front, and this prompt fails at its next chunk. With two prompts on
    /// their way a third one that would need staging buffers is refused before anything of it is read
    /// and before it takes the front, and the two go on. It may be read once one of them is.
    pub fn read(
        &mut self,
        rest: &[u32],
        session: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<Progress> {
        self.with_follower(session, |model, session, follower| {
            model.read_followed(rest, session, sampling, random, follower)
        })
    }

    /// `read`. With a `follower` the MTP layer reads the chunk behind the model.
    fn read_followed(
        &mut self,
        rest: &[u32],
        session: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
        follower: Option<&mut Follower<'_>>,
    ) -> Result<Progress> {
        // Every wait of this call for the front ends by one deadline (rule 4 of `front`).
        if let Some(front) = &mut self.front {
            front.begin();
        }
        self.band_wait = Duration::ZERO;
        if let Some(accel) = &mut self.accel {
            accel.read_logits = None;
        }
        let read = self.read_prompt(rest, session, sampling, random, follower);
        self.report.clone_from(&session.report);
        // Another prompt that is on its way stays so.
        match read {
            // Refused before anything changed: it is as far as it was, with its chunk staged.
            Err(_) if !session.broken => {}
            // A band has read all after its last chunk.
            Ok(Progress::Read(n)) => self.on_the_way.set(session.owner(), n < rest.len()),
            Ok(Progress::Drawn(_)) | Err(_) => self.on_the_way.set(session.owner(), false),
        }
        if let (true, Some(accel)) = (session.broken, &mut self.accel) {
            // It reads no more, so its chunk must not keep the buffers from others.
            accel.staged.take(session.serial);
        }
        read
    }

    /// Whether a whole prompt may now be read between two chunks of another: it reads in staged
    /// chunks, and no more than one prompt is on its way. Not while the model probes, because the
    /// probes of all prompts go on one list, nor while a front warms up.
    pub fn reads_between(&self) -> bool {
        self.accel.is_some()
            && self.head.is_some()
            && self.probe.is_none()
            && !self.warming()
            && self.on_the_way.len() <= 1
    }

    fn read_prompt(
        &mut self,
        rest: &[u32],
        session: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
        mut follower: Option<&mut Follower<'_>>,
    ) -> Result<Progress> {
        sampling.check().map_err(|e| RuntimeError::Invalid(e.0))?;
        if rest.is_empty() || rest.len() > session.remaining {
            return Err(RuntimeError::Invalid(
                "empty prompt or invalid cache capacity".into(),
            ));
        }
        if let Some(plan) = &session.plan
            && !plan.follows(session.len(), rest)
        {
            return Err(RuntimeError::Invalid(
                "this is not the prompt that the session was opened for".into(),
            ));
        }
        // Two prompts on their way need both sets of staging buffers. A third one that would need one
        // too is refused before it restores anything and before it takes the front from another.
        let restores = session.plan.as_ref().is_some_and(|p| p.hit.is_some());
        let stages = rest.len() > PREFILL_CHUNK || restores;
        if stages
            && self.accel.is_some()
            && !session.broken
            && self.on_the_way.others(session.serial) >= 2
        {
            return Err(RuntimeError::Invalid(
                "two other prompts are on their way: no third is read beside them".into(),
            ));
        }
        if restores {
            // The first restore decides whether the rest goes through the front.
            if session.is_empty() && !session.broken {
                session.report.clear();
                (session.piped, session.fell_back) = (false, false);
                self.open_seeded_front_for(session, rest);
            }
            return self.restore(session, follower);
        }
        if let Some(follower) = &mut follower {
            follower.start(self, session, rest[0]);
        }
        // A prompt opens. A long one goes through the front, if there is one.
        if session.is_empty() && !session.reading && !session.restored {
            session.report.clear();
            session.piped = false;
            session.fell_back = false;
            self.open_front_for(session, rest);
        }
        let wide = |ids: &[u32]| -> Vec<i64> { ids.iter().map(|&id| i64::from(id)).collect() };
        // After a restore the last chunk takes the path that it takes in a prompt read from the
        // start, because the bits of the two paths may differ. So does that of a prompt read in
        // chunks.
        if rest.len() <= PREFILL_CHUNK && !session.reading && !session.restored {
            let id = self.draw_followed(&wide(rest), session, sampling, random, follower)?;
            return Ok(Progress::Drawn(id));
        }
        let Some(mut accel) = self.accel.take() else {
            self.prefill(
                &[wide(&rest[..PREFILL_CHUNK])],
                std::slice::from_mut(session),
            )?;
            return Ok(Progress::Read(PREFILL_CHUNK));
        };
        let mut front = self.front.take();
        let front_of_it = front.as_mut();
        let res = self.read_staged(
            &mut accel,
            front_of_it,
            rest,
            session,
            sampling,
            random,
            follower,
        );
        self.front = front;
        self.accel = Some(accel);
        res
    }

    /// Starts the upload of `chunk`, the next tokens of the session, with the tables of the
    /// positions `at` of its tokens: those of the session on the main card, those that the order
    /// carries on a band. Steps the n-gram history of the session over it in either mode.
    ///
    /// The two waits make a slot safe whichever session used it last. Both events are of the slot:
    /// the upload that was queued last from its host buffers, and the last read of its buffers on the
    /// card that was queued whole. A read that failed on the way leaves no event. What the card still
    /// does of that one may see this chunk, and changes only the state of a session that is broken.
    fn stage(
        &self,
        accel: &mut ResidentAccel,
        session: &mut Session,
        chunk: &[u32],
        at: &[[usize; 3]],
        mode: StageMode,
    ) -> Result<()> {
        self.text.check_vocab(&self.embed, chunk, 2048)?;
        if at.len() != chunk.len() {
            return Err(RuntimeError::Invalid(format!(
                "{} positions for a chunk of {} tokens",
                at.len(),
                chunk.len()
            )));
        }
        let full = mode == StageMode::Full;
        // `read_prompt` lets no more than two prompts get here, so one is free.
        let slot = accel.staged.free(session.serial).ok_or_else(|| {
            RuntimeError::Invalid("the staging buffers hold chunks of two other prompts".into())
        })?;
        let held = accel.held.as_ref().expect("held before staging");
        let [ids_ptr, rope_ptr, ple_ptr] = [
            held.ids[slot].device_ptr(&accel.ple_copy_stream).0,
            held.rope[slot].device_ptr(&accel.ple_copy_stream).0,
            held.ple[slot].device_ptr(&accel.ple_copy_stream).0,
        ];
        // The last upload from the host buffers, if any, has to be over.
        accel.ple_uploaded[slot].synchronize()?;
        let ids_bytes = if full {
            chunk.len() * 4 * size_of::<u32>()
        } else {
            0
        };
        let rope_bytes = chunk.len() * 128 * size_of::<u16>();
        let host = accel.stage_pinned[slot].as_mut_slice();
        if full {
            for (four, &id) in host.as_chunks_mut::<16>().0.iter_mut().zip(chunk) {
                for one in four.as_chunks_mut::<4>().0 {
                    *one = id.to_ne_bytes();
                }
            }
        }
        self.attention
            .fill_rope_host_bytes_at(at, &mut host[STAGE_IDS_BYTES..STAGE_IDS_BYTES + rope_bytes]);
        let ids: Vec<i64> = chunk.iter().map(|&id| i64::from(id)).collect();
        let ple_ids = session.history.step(0, &self.manifest.ple_table, &ids)?;
        let ple_bytes = if full { ple_ids.len() * 128 } else { 0 };
        if ple_bytes > accel.ple_pinned[slot].len() {
            return Err(RuntimeError::Invalid("PLE chunk staging overflow".into()));
        }
        if full {
            self.pool.loaded().ple.gather_raw_rows(
                &ple_ids,
                &mut accel.ple_pinned[slot].as_mut_slice()[..ple_bytes],
            )?;
        }
        let copy = &accel.ple_copy_stream;
        // The last chunk that went through the device buffers has to be read.
        accel.ple_consumed[slot].wait_on(copy)?;
        let ids_from = accel.stage_pinned[slot].as_ptr();
        // SAFETY: the buffer holds `STAGE_IDS_BYTES + STAGE_ROPE_BYTES` bytes.
        let rope_from = unsafe { ids_from.byte_add(STAGE_IDS_BYTES) };
        memcpy_htod_async(ids_ptr, ids_from, ids_bytes, copy)?;
        memcpy_htod_async(rope_ptr, rope_from, rope_bytes, copy)?;
        memcpy_htod_async(ple_ptr, accel.ple_pinned[slot].as_ptr(), ple_bytes, copy)?;
        accel.ple_uploaded[slot].record(copy)?;
        accel.ple_rows[slot] = if full { Vec::new() } else { ple_ids };
        let staged = Staged {
            slot,
            tokens: chunk.len(),
            ple_bytes,
            mode,
        };
        accel.staged.put(slot, session.owner(), staged);
        session.staged = chunk.to_vec();
        Ok(())
    }

    /// A chunk that was staged with its RoPE alone for a front, and that reads on this card after
    /// all, gets what `stage` uploads in full: its ids and its PLE rows, the rows as the history
    /// gave them when it was staged. The history does not step again. The uploads go on the copy
    /// stream behind the wait for the chunk that read the device buffers last, which `stage` queued
    /// there, and `ple_uploaded` follows them.
    fn upgrade(
        &self,
        accel: &mut ResidentAccel,
        held: &Held,
        staged: &mut Staged,
        chunk: &[u32],
    ) -> Result<()> {
        let slot = staged.slot;
        let rows = std::mem::take(&mut accel.ple_rows[slot]);
        let ple_bytes = rows.len() * 128;
        if staged.mode != StageMode::RopeOnly
            || staged.tokens != chunk.len()
            || rows.is_empty()
            || ple_bytes > accel.ple_pinned[slot].len()
        {
            return Err(RuntimeError::Invalid(format!(
                "no chunk of {} tokens with {} PLE rows is staged for a front",
                chunk.len(),
                rows.len()
            )));
        }
        // The upload of its RoPE is over, and so is every upload before it from these buffers.
        accel.ple_uploaded[slot].synchronize()?;
        let host = accel.stage_pinned[slot].as_mut_slice();
        for (four, &id) in host.as_chunks_mut::<16>().0.iter_mut().zip(chunk) {
            for one in four.as_chunks_mut::<4>().0 {
                *one = id.to_ne_bytes();
            }
        }
        self.pool.loaded().ple.gather_raw_rows(
            &rows,
            &mut accel.ple_pinned[slot].as_mut_slice()[..ple_bytes],
        )?;
        let copy = &accel.ple_copy_stream;
        let ids_ptr = held.ids[slot].device_ptr(copy).0;
        let ple_ptr = held.ple[slot].device_ptr(copy).0;
        let ids_bytes = chunk.len() * 4 * size_of::<u32>();
        memcpy_htod_async(ids_ptr, accel.stage_pinned[slot].as_ptr(), ids_bytes, copy)?;
        memcpy_htod_async(ple_ptr, accel.ple_pinned[slot].as_ptr(), ple_bytes, copy)?;
        accel.ple_uploaded[slot].record(copy)?;
        staged.mode = StageMode::Full;
        staged.ple_bytes = ple_bytes;
        Ok(())
    }

    /// Reads the next chunk of a prompt on the resident path. A chunk of a prompt that `front`
    /// carries reads layers `0..k` there, and the RoPE alone is staged here.
    #[allow(clippy::too_many_arguments)]
    fn read_staged(
        &mut self,
        accel: &mut ResidentAccel,
        mut front: Option<&mut Front>,
        rest: &[u32],
        session: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
        mut follower: Option<&mut Follower<'_>>,
    ) -> Result<Progress> {
        let _guard = self.workspace.enter();
        if session.broken {
            session.check()?;
        }
        if accel.held.is_none() {
            accel.held = Some(Held::new(&self.stream)?);
        }
        session.broken = true;
        let past = session.len();
        let mut piped = front
            .as_deref()
            .is_some_and(|f| f.carries(session.serial, past));
        if session.piped && !piped && !session.fell_back {
            // Its next chunk, if staged, holds the RoPE alone: nothing here may read it. Another
            // prompt took the front, or the caller let it go: neither is a fault of the front.
            return Err(front::let_go(front.as_deref()));
        }
        let mut mode = match piped {
            true => StageMode::RopeOnly,
            false => StageMode::Full,
        };
        let (chunk, after) = rest.split_at(rest.len().min(PREFILL_CHUNK));
        if session.staged.is_empty() {
            self.timed_stage(accel, session, chunk, past, mode)?;
        }
        if session.staged != chunk {
            return Err(RuntimeError::Invalid(
                "the prompt changed between two chunks".into(),
            ));
        }
        // The upload of another prompt stays for that one.
        let mut staged = accel.staged.take(session.serial).ok_or_else(|| {
            RuntimeError::Invalid("the chunk that was staged for this prompt is gone".into())
        })?;
        session.staged.clear();
        let slot = staged.slot;
        accel.staged.read_from(slot);
        let held = accel.held.take().expect("held above");
        // None: this call waited for the front until its deadline, and reads the chunk no more.
        let read = (|| -> Result<Option<Scratch<u16>>> {
            if session.fell_back && staged.mode == StageMode::RopeOnly && !piped {
                // The front failed after this chunk was staged for it: it reads here, from what the
                // history gave when it was staged.
                self.upgrade(accel, &held, &mut staged, chunk)?;
                session.piped = false;
                session.fell_back = false;
            }
            if staged.mode != mode {
                // A chunk staged for one path would read garbage on the other.
                return Err(RuntimeError::Invalid(
                    "a front came or went in the middle of a prompt".into(),
                ));
            }
            let ran_out = front.as_deref().is_some_and(Front::ran_out);
            let Some(front) = front.as_deref_mut().filter(|_| piped) else {
                if ran_out {
                    // The prompt did not open on the front by the deadline: it reads here, in
                    // the next call.
                    return Ok(None);
                }
                let x = self.read_layers(accel, &held, staged, session, past, Start::Embed)?;
                return Ok(Some(x));
            };
            let fault = match self.read_piped(front, accel, &held, staged, session, past, rest)? {
                Ok(x) => return Ok(Some(x)),
                Err(fault) => fault,
            };
            // Nothing of the chunk is on the card yet: it reads here instead, and so does the
            // rest of the prompt.
            session.report.fell_back = !matches!(fault, front::Fault::Refused(_));
            front.fall_back(fault);
            (piped, mode) = (false, StageMode::Full);
            session.piped = false;
            self.upgrade(accel, &held, &mut staged, chunk)?;
            if front.ran_out() {
                // The others that the engine steps have stood still for the whole deadline: they
                // step before this chunk reads, in the next call, as one chunk on one card.
                return Ok(None);
            }
            let x = self.read_layers(accel, &held, staged, session, past, Start::Embed)?;
            Ok(Some(x))
        })();
        accel.held = Some(held);
        let Some(x) = read? else {
            // The chunk stays staged, in full: the next call finds it and reads it here. Nothing
            // of it reached the session, and the n-gram history stepped over it once.
            accel.staged.put(slot, session.owner(), staged);
            session.staged = chunk.to_vec();
            session.reading = true;
            session.broken = false;
            return Ok(Progress::Read(0));
        };
        // On this card whoever read the first layers: a front hands over what the last ones need.
        if let Some(follower) = follower.as_deref_mut() {
            if follower.turns_as_the_model(session) {
                let rope = &accel.held.as_ref().expect("held above").rope[slot];
                let rope = (
                    rope.slice(..chunk.len() * 64),
                    rope.slice(chunk.len() * 64..),
                );
                follower.read(self, &mut accel.aux_branch, &x, chunk, rope);
            } else {
                // The MTP layer turns by the index, as that of vLLM, and these tables turn by (T,
                // H, W): it gets its own. Unless it sees the images, when it turns by these.
                follower.read_by_index(self, &mut accel.aux_branch, &x, chunk, past);
            }
        }
        accel.ple_consumed[slot].record(&self.stream)?;
        session.advance(chunk.len());
        if !after.is_empty() {
            #[cfg(feature = "profile-live")]
            {
                crate::profile_live::end();
                crate::profile_live::drain(false)?;
            }
            self.save(session, follower)?;
            session.reading = true;
            let next = &after[..after.len().min(PREFILL_CHUNK)];
            self.timed_stage(accel, session, next, past + chunk.len(), mode)?;
            if let (true, Some(front)) = (piped, front) {
                // Rule 2 of `front`, once layers `k..` of this chunk are queued. The chunk is read
                // whatever comes of the order: on a fault the next call reads the chunk staged
                // above here.
                if let Err(fault) = front.order_next(past, rest) {
                    front.fall_back(fault);
                    session.fell_back = true;
                    session.report.fell_back = true;
                }
            }
            session.broken = false;
            return Ok(Progress::Read(chunk.len()));
        }
        if let (true, Some(front)) = (piped, front) {
            front.end_prompt();
        }
        session.piped = false;
        session.fell_back = false;
        session.reading = false;
        let Some(head) = &self.head else {
            // A band of layers ends after them and draws nothing.
            self.stream.synchronize()?;
            self.stream.context().check_err()?;
            #[cfg(feature = "profile-live")]
            {
                crate::profile_live::end();
                crate::profile_live::drain(true)?;
            }
            session.plan = None;
            session.broken = false;
            return Ok(Progress::Read(chunk.len()));
        };
        let head_started = Instant::now();
        let tail;
        let last_row = if x.len() > 8192 {
            let mut buf = crate::workspace::uninit::<u16>(&self.stream, 8192)?;
            let start = x.len() - 8192;
            self.stream.memcpy_dtod(&x.slice(start..), buf.write())?;
            tail = buf;
            &*tail
        } else {
            &*x
        };
        let norm = self
            .text
            .rms_norm(last_row, &head.norm, 2048, self.eps, None)?;
        let mixed = self
            .text
            .final_mixer(&norm, &head.down, &head.up, 2048, 4)?;
        let logits = self.text.lm_head(&mixed, &head.lm_head, 2048)?;
        let id = self.draw_row(logits.slice(0..), &session.steer, sampling, random)?;
        if accel.keep_read_logits {
            accel.read_logits = Some(self.stream.clone_dtoh(&logits.slice(0..))?);
        }
        live!(main, self.stream, "head");
        let waiting = Instant::now();
        self.stream.synchronize()?;
        if self.probe.is_some() {
            session.report.head += waiting - head_started;
            session.report.final_wait += waiting.elapsed();
        }
        self.stream.context().check_err()?;
        #[cfg(feature = "profile-live")]
        {
            crate::profile_live::end();
            crate::profile_live::drain(true)?;
        }
        session.plan = None;
        session.broken = false;
        Ok(Progress::Drawn(id))
    }

    /// Writes the vectors of `images` over the embedding `x` of the tokens `[past, past + n)`, in
    /// all four residual streams of each token, as the reference does with `<|image_pad|>`. Only
    /// the part of an image inside the chunk: an image may lie across its start or its end. Nothing
    /// without image tokens in the chunk.
    fn put_images(
        &self,
        images: &[PromptImage],
        past: usize,
        n: usize,
        x: &mut Scratch<u16>,
    ) -> Result<()> {
        self.put_rows(&crate::prompt_image::image_rows(images, past, n), n, x)
    }

    /// What `put_images` writes, from the pieces of a chunk of `n` tokens as
    /// [`crate::prompt_image::image_rows`] gives them: the one way the vectors of an image go in,
    /// on the main card and on a band, which gets the pieces with the order of the chunk.
    fn put_rows(&self, pieces: &[(usize, &[u16])], n: usize, x: &mut Scratch<u16>) -> Result<()> {
        self.text.put_image_rows(pieces, n, x)
    }

    /// As `stage`, and while probing it counts the time to the last read.
    fn timed_stage(
        &mut self,
        accel: &mut ResidentAccel,
        session: &mut Session,
        chunk: &[u32],
        past: usize,
        mode: StageMode,
    ) -> Result<()> {
        let started = Instant::now();
        let at = session.positions(past, chunk.len());
        self.stage(accel, session, chunk, &at, mode)?;
        if self.probe.is_some() {
            session.report.stage += started.elapsed();
        }
        Ok(())
    }

    /// Runs a staged chunk through the layers from where `start` says on, and returns its hidden
    /// rows. A start after layer 0 skips the embedding and the PLE layer, and its first layer
    /// prepares its own input, as the layer after a cut does.
    fn read_layers(
        &mut self,
        accel: &mut ResidentAccel,
        held: &Held,
        staged: Staged,
        cache: &mut Session,
        past: usize,
        start: Start,
    ) -> Result<Scratch<u16>> {
        let (slot, tokens) = (staged.slot, staged.tokens);
        let weight_scale = self.pool.loaded().ple.weight_scale_bf16();
        let ple_layer = self.manifest.config.ple_layer();
        let num_layers = self.manifest.config.text_config.num_hidden_layers;
        // Without a cut, a probe takes the end of the layers for one.
        let probe_at = if self.cut == 0 { num_layers } else { self.cut };
        // A read that starts later is timed by its caller.
        let mut timer = match (&self.probe, &start) {
            (Some(_), Start::Embed | Start::Band(_)) => Some(idle(&self.stream, accel)?),
            _ => None,
        };
        cache.grow(tokens)?;
        #[cfg(feature = "profile-live")]
        crate::profile_live::begin(&self.stream, &accel.aux_branch, tokens)?;
        accel.ple_uploaded[slot].wait_on(&self.stream)?;
        live!(main, self.stream, "wait_upload");
        let (first, mut x) = match start {
            Start::Embed | Start::Band(_) => {
                let mut x = self.text.embedding_device_ids(
                    &self.embed,
                    held.ids[slot].slice(..tokens * 4),
                    tokens * 4,
                    2048,
                )?;
                match &start {
                    Start::Band(carried) => self.put_rows(&carried.rows(), tokens, &mut x)?,
                    _ => self.put_images(&cache.images, past, tokens, &mut x)?,
                }
                (0, x)
            }
            Start::At(first, x, carried) => {
                // The rows of a front hold the vectors and the positions of the images only if the
                // order of the chunk carried them, those of this session: a session that got images
                // after its orders went never reads rows read without them.
                crate::prompt_image::front_read_them(
                    &cache.images,
                    carried.as_deref(),
                    past,
                    tokens,
                )
                .map_err(RuntimeError::Invalid)?;
                if first <= ple_layer || first >= num_layers || x.len() != tokens * 4 * 2048 {
                    return Err(RuntimeError::Invalid(format!(
                        "no read of {tokens} tokens starts before layer {first} on {} values",
                        x.len()
                    )));
                }
                (first, x)
            }
        };
        let rope_half = tokens * 64;
        let rope_views = crate::attention::RopeViews {
            cos: held.rope[slot].slice(..rope_half),
            sin: held.rope[slot].slice(rope_half..rope_half * 2),
            past,
            len: tokens,
        };
        live!(main, self.stream, "embed");
        let mut next_attn_hyper: Option<crate::decoder::HyperOutput> = None;
        for i in first..num_layers {
            if i == ple_layer {
                #[cfg(feature = "profile-live")]
                crate::profile_live::line_up(&accel.aux_branch, &self.stream, "wait_main_ple")?;
                let embeddings = self
                    .ple
                    .scale_raw_view(held.ple[slot].slice(..staged.ple_bytes), weight_scale)?;
                let update = self.ple.forward_with_aux(
                    &embeddings,
                    &x,
                    &mut cache.ple,
                    Some(&mut accel.aux_branch),
                )?;
                live!(aux, accel.aux_branch.stream, "ple");
                x = self.decoder.add(&x, &update)?;
                live!(main, self.stream, "ple");
            }
            let pair = &self.resident[i];
            let layer = &pair.decoder;
            let a = match next_attn_hyper.take() {
                Some(hyp) => hyp,
                None => {
                    self.decoder
                        .hyper_with_aux(&x, &layer.attn, Some(&mut accel.aux_branch))?
                }
            };
            let block = match (&pair.attention, &mut cache.layers[i]) {
                (AttentionWeights::Delta(w), State::Delta(c)) => {
                    let aux = Some(&mut accel.aux_branch);
                    let block = self.attention.delta_with_aux(&a.mixed, w, c, aux)?;
                    live!(main, self.stream, "delta_out");
                    block
                }
                (AttentionWeights::Qsa(w), State::Qsa(c)) => {
                    self.attention
                        .qsa_with_rope_views(
                            &a.mixed,
                            w,
                            c,
                            &rope_views,
                            Some(&mut accel.aux_branch),
                        )?
                        .0
                }
                _ => return Err(RuntimeError::Invalid("attention state mismatch".into())),
            };
            let m = self.decoder.residual_and_hyper_prequant_with_aux(
                x.write(),
                &block,
                &a.injection,
                &layer.mlp,
                Some(&mut accel.aux_branch),
            )?;
            let moe = self.decoder.sparse_moe_output_prequant_with_aux(
                &m.mixed,
                &m.x_fp8,
                &m.act_scales,
                layer,
                Some(&mut accel.aux_branch),
            )?;
            if i + 1 < num_layers && i + 1 != ple_layer && i + 1 != self.cut {
                let hyp = self.decoder.residual_and_hyper_with_aux(
                    x.write(),
                    &moe,
                    &m.injection,
                    &self.resident[i + 1].decoder.attn,
                    Some(&mut accel.aux_branch),
                )?;
                next_attn_hyper = Some(hyp);
            } else {
                self.decoder
                    .residual_in_place(x.write(), &moe, &m.injection)?;
                live!(main, self.stream, "residual");
            }
            if let Some(start) = timer
                && i + 1 == probe_at
            {
                let front = idle(&self.stream, accel)? - start;
                let rows = self.stream.clone_dtoh(&*x)?;
                let rows: Vec<u8> = rows.iter().flat_map(|w| w.to_le_bytes()).collect();
                let cut = hex(&Sha256::digest(&rows));
                let back = Duration::ZERO;
                let probe = self.probe.as_mut().expect("on while timed");
                probe.push(ChunkProbe {
                    tokens,
                    front,
                    back,
                    cut,
                });
                timer = Some(Instant::now());
            }
        }
        if let Some(start) = timer
            && probe_at < num_layers
        {
            let back = idle(&self.stream, accel)? - start;
            let probe = self.probe.as_mut().and_then(|p| p.last_mut());
            probe.expect("the cut came first").back = back;
        }
        Ok(x)
    }

    /// Decodes up to [`MAX_ROWS`] rows at once and draws a token after each. Every session gets
    /// the tokens it would get alone, bit for bit. An error ends only the session it belongs to,
    /// unless the card itself failed.
    pub fn step(&mut self, feeds: &mut [Feed<'_>]) -> Vec<Result<Vec<u32>>> {
        let Some(mut accel) = self.accel.take() else {
            return feeds.iter_mut().map(|f| self.step_alone(f)).collect();
        };
        let drawn = self.step_rows(&mut accel, feeds, None);
        self.accel = Some(accel);
        drawn
    }

    fn step_alone(&mut self, feed: &mut Feed<'_>) -> Result<Vec<u32>> {
        feed.tokens
            .iter()
            .map(|&token| {
                let token = [i64::from(token)];
                self.forward_draw(&token, feed.session, feed.sampling, feed.random)
            })
            .collect()
    }

    /// With `keep` the hidden row after the last layer of each feed, which then has one token, goes to
    /// this address, unless it is 0.
    fn step_rows(
        &mut self,
        accel: &mut ResidentAccel,
        feeds: &mut [Feed<'_>],
        keep: Option<&[u64]>,
    ) -> Vec<Result<Vec<u32>>> {
        let _guard = self.workspace.enter();
        // A group and its first row for every session that takes part.
        let (mut groups, mut past) = (0, Vec::new());
        let input = StepInput::new(accel.h_step_in.as_mut_slice());
        let first: Vec<Result<usize>> = feeds
            .iter_mut()
            .map(|feed| {
                let first = past.len();
                self.fill(input, groups, first, feed)?;
                groups += 1;
                past.extend((0..feed.tokens.len()).map(|i| feed.session.len() + i));
                Ok(first)
            })
            .collect();
        let rows = past.len();
        let launched = match rows {
            0 => Ok(()),
            _ => {
                // By row: a feed that was refused has none.
                let taken = |(place, first): (&u64, &Result<_>)| first.is_ok().then_some(*place);
                let places = keep.map(|keep| keep.iter().zip(&first).filter_map(taken).collect());
                self.launch_step(accel, rows, self.attention.regime(past), places)
            }
        };
        let failed = launched
            .err()
            .map(|e| format!("the decode step failed: {e}"));
        let draw = |(feed, first): (&mut Feed<'_>, Result<usize>)| {
            let first = first?;
            if let Some(what) = &failed {
                return Err(RuntimeError::Invalid(what.clone()));
            }
            feed.session.advance(feed.tokens.len());
            let steer = &feed.session.steer;
            let drawn: Result<_> = (first..first + feed.tokens.len())
                .map(|row| self.draw(accel, row, steer, feed.sampling, feed.random))
                .collect();
            feed.session.broken = drawn.is_err();
            drawn
        };
        feeds.iter_mut().zip(first).map(draw).collect()
    }

    /// Writes the rows of `feed` into the step as group `g`, and backs their KV.
    fn fill(
        &self,
        input: &mut StepInput,
        g: usize,
        first: usize,
        feed: &mut Feed<'_>,
    ) -> Result<()> {
        let sampling = feed.sampling;
        sampling.check().map_err(|e| RuntimeError::Invalid(e.0))?;
        let (n, session) = (feed.tokens.len(), &mut *feed.session);
        session.check()?;
        // A step finds the PLE state after that of the 40 layers.
        if session.layers.len() != PLE_STATE {
            return Err(RuntimeError::Invalid(
                "a band of layers does not decode".into(),
            ));
        }
        if n == 0 || first + n > MAX_ROWS || n > session.remaining {
            return Err(RuntimeError::Invalid(format!(
                "cannot decode {n} rows after {first} others, with room for {}",
                session.remaining
            )));
        }
        if n > 1 && !session.steer.is_none() {
            // What it says holds for the next draw alone.
            return Err(RuntimeError::Invalid(format!(
                "a session with a steer takes one token a step, not {n}"
            )));
        }
        self.text.check_vocab(&self.embed, feed.tokens, 2048)?;
        // A step embeds ids alone: the vectors of an image go in with the prompt read.
        if !crate::prompt_image::image_rows(&session.images, session.len(), n).is_empty() {
            return Err(RuntimeError::Invalid(
                "a decode step cannot read the tokens of an image".into(),
            ));
        }
        session.grow(n)?;
        session.broken = true;
        session.plan = None;
        let ids: Vec<i64> = feed.tokens.iter().map(|&id| i64::from(id)).collect();
        let ple_ids = session.history.step(0, &self.manifest.ple_table, &ids)?;
        if ple_ids.len() * 128 != n * 2048 {
            return Err(RuntimeError::Invalid("unexpected PLE row size".into()));
        }
        let ple = input.ple[first..first + n].as_flattened_mut();
        self.pool.loaded().ple.gather_raw_rows(&ple_ids, ple)?;
        input.group(g, first, n);
        for (layer, addresses) in session.addresses.iter().enumerate() {
            input.state(layer, g, addresses);
        }
        // As `TextOps::sample_row`.
        let temperature = sampling.temperature.max(0.01);
        for (i, &token) in feed.tokens.iter().enumerate() {
            // `past` is the slot in the KV, which the kernels need. The tables turn by the
            // position, which lags behind it after an image.
            let (row, past) = (first + i, session.len() + i);
            let at = crate::prompt_image::position(&session.images, past);
            let (cos, sin) = self.attention.rotary_step_at(at);
            input.id[row] = token;
            input.past[row] = past as i32;
            input.cos[row].copy_from_slice(&cos);
            input.sin[row].copy_from_slice(&sin);
            input.min_p[row] = u32::from(sampling.temperature != 0. && sampling.min_p > 0.);
            input.temperature[row] = temperature;
            input.ln_min_p[row] = sampling.min_p.ln();
        }
        Ok(())
    }

    /// With `places` the step leaves its rows for the MTP layer there, if it can. What it cannot
    /// have for that, buffers or a recorded graph, makes it a plain step, and `kept_fault` says why:
    /// the answers never pay for it.
    fn launch_step(
        &mut self,
        accel: &mut ResidentAccel,
        rows: usize,
        regime: Regime,
        places: Option<Vec<u64>>,
    ) -> Result<()> {
        Head::of(&self.head)?;
        // Of this step alone: one that failed before anybody took it must not reach the next.
        accel.kept_fault = None;
        let mut kept = None;
        if let Some(places) = &places {
            match self.kept_buffers(accel) {
                Ok(mut made) => {
                    made.fill(places);
                    kept = Some(made);
                }
                Err(e) => accel.kept_fault = Some(e),
            }
        }
        let mut held = match accel.held.take() {
            Some(held) => held,
            None => Held::new(&self.stream)?,
        };
        let stream = self.stream.clone();
        let key = (rows, regime);
        let mut launch = || -> Result<()> {
            #[cfg(feature = "profile-live")]
            if crate::profile_live::on() {
                crate::profile_live::begin(&stream, &accel.aux_branch, rows)?;
                self.record_step(accel, &mut held, kept.as_mut(), rows, regime)?;
                crate::profile_live::end();
                stream.synchronize()?;
                stream.context().check_err()?;
                return crate::profile_live::drain(true);
            }
            // Steps that keep their hidden rows are other graphs. Those without stay what they are.
            let mut keeping = kept.is_some();
            if let Some(kept) = kept.as_mut().filter(|k| !k.graphs.contains_key(&key)) {
                kept.evict();
                match self.record_graph(accel, &mut held, Some(&mut *kept), rows, regime) {
                    Ok((graph, bytes)) => {
                        kept.graphs.insert(key, (graph, 0, bytes));
                        kept.recorded += 1;
                        kept.most = kept.most.max(drafting::held_bytes(&kept.graphs));
                    }
                    Err(e) => {
                        accel.kept_fault = Some(e);
                        keeping = false;
                    }
                }
            }
            if !keeping && !held.graphs.contains_key(&key) {
                if held.graphs.len() >= MAX_GRAPHS {
                    let oldest = held.graphs.iter().min_by_key(|(_, (_, used, _))| *used);
                    let oldest = *oldest.expect("the cache is full").0;
                    held.graphs.remove(&oldest);
                    held.evicted += 1;
                }
                let (graph, bytes) = self.record_graph(accel, &mut held, None, rows, regime)?;
                held.graphs.insert(key, (graph, 0, bytes));
                held.recorded += 1;
                held.most = held.most.max(drafting::held_bytes(&held.graphs));
            }
            held.steps += 1;
            let steps = held.steps;
            let graph = match kept.as_mut().filter(|_| keeping) {
                Some(kept) => {
                    let (graph, used, _) = kept.graphs.get_mut(&key).expect("recorded above");
                    *used = steps;
                    &*graph
                }
                None => {
                    let (graph, used, _) = held.graphs.get_mut(&key).expect("recorded above");
                    *used = steps;
                    &*graph
                }
            };
            graph.launch(&stream)?;
            stream.synchronize()?;
            stream.context().check_err()?;
            Ok(())
        };
        let launched = launch();
        accel.held = Some(held);
        if kept.is_some() {
            accel.kept = kept;
        }
        launched
    }

    /// Records a decode step, as [`Model::record_step`] does it. Gives the graph and the memory of the
    /// card that went while it was recorded.
    fn record_graph(
        &mut self,
        accel: &mut ResidentAccel,
        held: &mut Held,
        kept: Option<&mut drafting::Kept>,
        rows: usize,
        regime: Regime,
    ) -> Result<(CuGraphExec, usize)> {
        let (started, stream) = (Instant::now(), self.stream.clone());
        stream.synchronize()?;
        accel.aux_branch.stream.synchronize()?;
        #[cfg(test)]
        if kept.is_some() {
            let poke = drafting::KeptPoke::Record;
            if accel.kept_poke.take_if(|p| *p == poke).is_some() {
                return Err(RuntimeError::Invalid(
                    "the test took the graph of a kept step".into(),
                ));
            }
        }
        let free = stream.context().mem_get_info()?.0;
        let keeps = kept.is_some();
        let graph = CuGraphExec::capture(&stream, || {
            self.record_step(accel, held, kept, rows, regime)
        })?;
        let bytes = free.saturating_sub(stream.context().mem_get_info()?.0);
        // One reading for both, so that the part is never more than the whole.
        let took = started.elapsed();
        held.recording += took;
        if keeps {
            held.kept_recording += took;
        }
        Ok((graph, bytes))
    }

    /// Everything one decode step does on the card, from the host buffers and back. The rows after
    /// the last layer go where `kept` says, if somebody wants them.
    fn record_step(
        &mut self,
        accel: &mut ResidentAccel,
        held: &mut Held,
        kept: Option<&mut drafting::Kept>,
        rows: usize,
        regime: Regime,
    ) -> Result<()> {
        memcpy_htod_async(
            held.input.device_ptr(&self.stream).0,
            accel.h_step_in.as_ptr(),
            STEP_BYTES,
            &self.stream,
        )?;
        live!(main, self.stream, "upload");
        let step = Step::new(&held.input, rows, regime);
        let aux = &mut accel.aux_branch;
        let mut x = self.text.embedding_rows(&self.embed, &step, 2048)?;
        let ple = self
            .ple
            .scale_raw_view(step.ple(), self.pool.loaded().ple.weight_scale_bf16())?;
        live!(main, self.stream, "embed");
        let ple_layer = self.manifest.config.ple_layer();
        let mut next = None;
        for (i, pair) in self.resident.iter().enumerate() {
            if i == ple_layer {
                #[cfg(feature = "profile-live")]
                crate::profile_live::line_up(aux, &self.stream, "wait_main_ple")?;
                let update = self.ple.forward_rows(&ple, &x, &step, aux)?;
                live!(aux, aux.stream, "ple");
                x = self.decoder.add(&x, &update)?;
                live!(main, self.stream, "ple");
            }
            let layer = &pair.decoder;
            let a = match next.take() {
                Some(a) => a,
                None => self.decoder.hyper_rows(&x, &layer.attn, aux)?,
            };
            let block = match &pair.attention {
                AttentionWeights::Delta(w) => {
                    self.attention.delta_rows(&a.mixed, w, &step, i, aux)?
                }
                AttentionWeights::Qsa(w) => self.attention.qsa_rows(&a.mixed, w, &step, i, aux)?,
            };
            let m = self.decoder.residual_and_hyper_prequant_rows(
                x.write(),
                &block,
                &a.injection,
                &layer.mlp,
                aux,
            )?;
            let moe = self.decoder.sparse_moe_rows(&m, layer, aux)?;
            match self.resident.get(i + 1) {
                Some(after) if i + 1 != ple_layer => {
                    let hyper = &after.decoder.attn;
                    let a = self.decoder.residual_and_hyper_rows(
                        x.write(),
                        &moe,
                        &m.injection,
                        hyper,
                        aux,
                    )?;
                    next = Some(a);
                }
                _ => {
                    self.decoder
                        .residual_in_place(x.write(), &moe, &m.injection)?;
                    live!(main, self.stream, "residual");
                }
            }
        }
        if let Some(kept) = kept {
            kept.record(&self.stream, &x)?;
        }
        let head = Head::of(&self.head)?;
        let mut norm = crate::workspace::uninit::<u16>(&self.stream, x.len())?;
        let (stream, out) = (&self.stream, norm.write());
        self.text
            .rms_norm_rows(stream, &x, &head.norm, out, 2048, self.eps, rows)?;
        let mixed = self.text.final_mixer_rows(&norm, &head.down, &head.up)?;
        self.text
            .lm_head_rows(&mixed, &head.lm_head, 2048, held.logits.write())?;
        let logits = held.logits.slice(..rows * VOCAB);
        self.text.sample_rows(logits, &step, held.samples.write())?;
        live!(main, self.stream, "head");
        memcpy_dtoh_async(
            accel.h_sample_out.as_mut_ptr(),
            held.samples.device_ptr(&self.stream).0,
            rows * SAMPLE_WORDS * size_of::<u32>(),
            &self.stream,
        )
    }

    /// The token drawn after one row of the last step.
    fn draw(
        &self,
        accel: &ResidentAccel,
        row: usize,
        steer: &Steer,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        if !steer.is_none() {
            // What the step drew from the logits as they are is left alone.
            let logits = &accel.held.as_ref().expect("a step ran").logits;
            let logits = logits.slice(row * VOCAB..(row + 1) * VOCAB);
            return self.draw_row(logits, steer, sampling, random);
        }
        let bytes = SAMPLE_WORDS * size_of::<u32>();
        let words = &accel.h_sample_out.as_slice()[row * bytes..(row + 1) * bytes];
        window::draw_sample(words, sampling, random, || {
            let logits = &accel.held.as_ref().expect("a step ran").logits;
            let logits = logits.slice(row * VOCAB..(row + 1) * VOCAB);
            Ok(self
                .stream
                .clone_dtoh(&logits)?
                .iter()
                .map(|&v| rllm_checkpoint::fp8::bf16_to_f32(v))
                .collect())
        })
    }

    /// Process one chunk per sequence, drawing the next token on GPU without copying all logits.
    pub fn forward_draw(
        &mut self,
        tokens: &[i64],
        cache: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        self.draw_followed(tokens, cache, sampling, random, None)
    }

    fn draw_followed(
        &mut self,
        tokens: &[i64],
        cache: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
        mut follower: Option<&mut Follower<'_>>,
    ) -> Result<u32> {
        sampling.check().map_err(|e| RuntimeError::Invalid(e.0))?;
        // Before anything changes the session.
        Head::of(&self.head)?;
        // A last token that is of an image takes the layers below, which read its vector.
        let of_image = !crate::prompt_image::image_rows(&cache.images, cache.len(), 1).is_empty();
        if let [token] = *tokens
            && self.accel.is_some()
            && !of_image
        {
            let token = u32::try_from(token).map_err(|_| {
                RuntimeError::Invalid(format!("token {token} outside vocabulary {VOCAB}"))
            })?;
            let feed = Feed {
                session: cache,
                tokens: &[token],
                sampling,
                random,
            };
            let feeds = &mut [feed];
            let place = follower.as_deref_mut().map_or(0, |f| f.place(self));
            let drawn = match place {
                0 => self.step(feeds),
                place => self.step_kept(feeds, &[place]),
            };
            // Taken whether the step drew or not, so it never waits for another step.
            let fault = self.take_kept_fault();
            let drawn = { drawn }.pop().expect("one result per feed")?;
            if let Some(follower) = follower {
                match fault {
                    None => follower.placed(self),
                    Some(e) => follower.fail(drafting::Stage::Read, e),
                }
            }
            return Ok(drawn[0]);
        }

        let _guard = self.workspace.enter();
        let hidden = self.run_layers(
            std::slice::from_ref(&tokens.to_vec()),
            std::slice::from_mut(cache),
            None,
        )?;
        if let Some(follower) = follower {
            follower.read_alone(self, &hidden[0], tokens);
        }
        let logits = self.last_logits(&hidden[0])?;
        let id = self.draw_row(logits.slice(0..), &cache.steer, sampling, random)?;
        if let Some(accel) = self.accel.as_mut().filter(|a| a.keep_read_logits) {
            accel.read_logits = Some(self.stream.clone_dtoh(&logits.slice(0..))?);
        }
        cache.remaining -= tokens.len();
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "other")?;
        self.stream.synchronize()?;
        #[cfg(feature = "profile")]
        crate::profile::finish(tokens.len())?;
        self.stream.context().check_err()?;
        cache.broken = false;
        Ok(id)
    }

    /// The logits after the last of the rows `x` that the layers gave.
    fn last_logits(&mut self, x: &Scratch<u16>) -> Result<Scratch<u16>> {
        let tail;
        let last_row = if x.len() > 8192 {
            let mut buf = crate::workspace::uninit::<u16>(&self.stream, 8192)?;
            let start = x.len() - 8192;
            self.stream.memcpy_dtod(&x.slice(start..), buf.write())?;
            tail = buf;
            &*tail
        } else {
            &**x
        };
        let head = Head::of(&self.head)?;
        let norm = self
            .text
            .rms_norm(last_row, &head.norm, 2048, self.eps, None)?;
        let mixed = self
            .text
            .final_mixer(&norm, &head.down, &head.up, 2048, 4)?;
        self.text.lm_head(&mixed, &head.lm_head, 2048)
    }

    fn run(
        &mut self,
        tokens: &[Vec<i64>],
        caches: &mut [Session],
        observe: Option<&mut Observer<'_>>,
        mode: OutputMode,
    ) -> Result<Vec<Vec<u16>>> {
        // Before anything changes the sessions.
        if mode != OutputMode::None {
            Head::of(&self.head)?;
        }
        let _guard = self.workspace.enter();
        let hidden = self.run_layers(tokens, caches, observe)?;
        let mut outputs = Vec::new();
        for ((x, c), ids) in hidden.iter().zip(caches.iter_mut()).zip(tokens) {
            if mode != OutputMode::None {
                let head = Head::of(&self.head)?;
                let norm = self.text.rms_norm(x, &head.norm, 2048, self.eps, None)?;
                let mixed = self
                    .text
                    .final_mixer(&norm, &head.down, &head.up, 2048, 4)?;
                let logits = self.text.lm_head(&mixed, &head.lm_head, 2048)?;
                let first = if mode == OutputMode::All {
                    0
                } else {
                    logits.len() - VOCAB
                };
                outputs.push(self.stream.clone_dtoh(&logits.slice(first..))?);
            }
            c.remaining -= ids.len();
        }
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "other")?;
        if mode != OutputMode::None || cfg!(feature = "profile") {
            self.stream.synchronize()?;
        }
        #[cfg(feature = "profile")]
        crate::profile::finish(tokens[0].len())?;
        self.stream.context().check_err()?;
        for cache in caches {
            cache.broken = false;
        }
        Ok(outputs)
    }

    /// What enters layer 0 for the next tokens `ids` of `session`: the embedding of each in four
    /// contiguous streams, as the reference repeats it, or the vector of its image.
    fn chunk_embedding(&self, ids: &[i64], session: &Session) -> Result<Scratch<u16>> {
        let repeated: Vec<_> = ids.iter().flat_map(|&id| [id; 4]).collect();
        let mut x = self.text.embedding(&self.embed, &repeated, 2048)?;
        self.put_images(&session.images, session.len(), ids.len(), &mut x)?;
        Ok(x)
    }

    /// The RoPE tables of the tokens `[past, past + n)` of a prompt with `images`.
    fn chunk_rope(&self, images: &[PromptImage], past: usize, n: usize) -> Result<DeviceRope> {
        let at = crate::prompt_image::positions(images, past, n);
        self.attention.upload_rope_at(past, &at)
    }

    fn run_layers(
        &mut self,
        tokens: &[Vec<i64>],
        caches: &mut [Session],
        mut observe: Option<&mut Observer<'_>>,
    ) -> Result<Vec<crate::workspace::Scratch<u16>>> {
        if tokens.is_empty()
            || tokens.len() != caches.len()
            || tokens
                .iter()
                .zip(caches.iter())
                .any(|(ids, c)| ids.is_empty() || ids.len() > c.remaining)
        {
            return Err(RuntimeError::Invalid(
                "empty input or invalid cache capacity".into(),
            ));
        }
        for cache in caches.iter() {
            cache.check()?;
        }
        for (ids, cache) in tokens.iter().zip(caches.iter_mut()) {
            cache.broken = true;
            cache.plan = None;
            cache.grow(ids.len())?;
        }
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "start")?;
        let mut hidden = Vec::new();
        for (ids, cache) in tokens.iter().zip(caches.iter()) {
            hidden.push(self.chunk_embedding(ids, cache)?);
        }
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "embed")?;
        let ple_layer = self.manifest.config.ple_layer();
        let mut ple_embs = Vec::with_capacity(tokens.len());
        for (ids, cache) in tokens.iter().zip(caches.iter_mut()) {
            let ple_ids = cache.history.step(0, &self.manifest.ple_table, ids)?;
            self.ple_raw.resize(ple_ids.len() * 128, 0);
            self.pool
                .loaded()
                .ple
                .gather_raw_rows(&ple_ids, &mut self.ple_raw)?;
            let raw_dev = crate::workspace::upload(&self.stream, &self.ple_raw)?;
            ple_embs.push(Some(
                self.ple
                    .scale_raw(&raw_dev, self.pool.loaded().ple.weight_scale_bf16())?,
            ));
        }
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "ple")?;
        let mut ropes: Vec<Option<DeviceRope>> = (0..tokens.len()).map(|_| None).collect();
        let mut window = None;
        for i in 0..self.manifest.config.text_config.num_hidden_layers {
            let transient;
            let pair = if let Some(layer) = self.resident.get(i) {
                layer
            } else {
                if i >= 2 && (i - 2) % 4 == 0 {
                    drop(window.take());
                    window = Some(Weights::window(
                        self.dir,
                        &self.manifest,
                        &self.stream,
                        i..(i + 4).min(40),
                    )?);
                }
                transient = Layer::load(window.as_ref().unwrap_or(&self.pool), i)?;
                &transient
            };
            let layer = &pair.decoder;
            let weights = &pair.attention;
            for (j, (x, cache)) in hidden.iter_mut().zip(caches.iter_mut()).enumerate() {
                if i == ple_layer {
                    let embeddings = ple_embs[j]
                        .take()
                        .ok_or_else(|| RuntimeError::Invalid("missing PLE embeddings".into()))?;
                    let update = self.ple.forward(&embeddings, x, &mut cache.ple)?;
                    *x = self.decoder.add(x, &update)?;
                    #[cfg(feature = "profile")]
                    crate::profile::mark(&self.stream, "ple")?;
                }
                let a = self.decoder.hyper(x, &layer.attn)?;
                #[cfg(feature = "profile")]
                crate::profile::mark(&self.stream, "hyper_attn")?;
                #[cfg(feature = "profile")]
                if crate::profile::hashing() {
                    crate::profile::words(&self.stream.clone_dtoh(&a.mixed)?);
                }
                let block = match (weights, &mut cache.layers[i]) {
                    (AttentionWeights::Delta(w), State::Delta(c)) => {
                        self.attention.delta(&a.mixed, w, c)?
                    }
                    (AttentionWeights::Qsa(w), State::Qsa(c)) => {
                        let rope = match &ropes[j] {
                            Some(r) => r,
                            None => {
                                let (past, n) = (c.past(), tokens[j].len());
                                ropes[j].insert(self.chunk_rope(&cache.images, past, n)?)
                            }
                        };
                        self.attention.qsa_with_rope(&a.mixed, w, c, rope)?.0
                    }
                    _ => return Err(RuntimeError::Invalid("attention state mismatch".into())),
                };
                #[cfg(feature = "profile")]
                crate::profile::mark(&self.stream, "attention_other")?;
                #[cfg(feature = "profile")]
                if crate::profile::hashing() {
                    crate::profile::words(&self.stream.clone_dtoh(&block)?);
                }
                let middle = self.decoder.residual(x, &block, &a.injection)?;
                let m = self.decoder.hyper(&middle, &layer.mlp)?;
                #[cfg(feature = "profile")]
                crate::profile::mark(&self.stream, "hyper_mlp")?;
                let moe = self.decoder.sparse_moe_output(&m.mixed, layer)?;
                *x = self.decoder.residual(&middle, &moe, &m.injection)?;
                #[cfg(feature = "profile")]
                crate::profile::mark(&self.stream, "other")?;
                if let Some(f) = observe.as_mut() {
                    f(j, i, &self.stream.clone_dtoh(x)?)?;
                }
            }
        }
        Ok(hidden)
    }
}
pub type Observer<'a> = dyn FnMut(usize, usize, &[u16]) -> Result<()> + 'a;

#[cfg(any(test, feature = "testing"))]
pub mod testing;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod budget {
    use super::*;

    #[test]
    fn kv_pages_take_what_the_card_has_left() {
        const PAGE: u64 = 2 << 20;
        let full = 4 * 2640;
        // RTX PRO 5000: 47,862 MiB free with a context, 1,536 set aside by the topology, 37,774
        // in the plan for four sessions.
        let free = (47_862 - 1_536 - 37_774) << 20;
        let pages = default_pages(free, PAGE, full);
        assert_eq!(pages, 3892);
        // Two full contexts do not fit, one does with room for others.
        assert!((2640 + 1000..2 * 2640).contains(&pages));
        assert_eq!(default_pages(1 << 40, PAGE, full), full);
        assert_eq!(default_pages(KV_SPARE + PAGE - 1, PAGE, full), 0);
        assert_eq!(default_pages(0, PAGE, full), 0);
    }
}
