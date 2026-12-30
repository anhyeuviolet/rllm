//! Images in requests: where they are taken from the messages ([`source`]), where they are decoded
//! ([`prepare`]), what they may hold in RAM ([`budget`]), the encoder that turns them into vectors
//! behind a trait ([`ImageEncoder`]): the real one on a card ([`card`]) or one for tests
//! ([`fake`]), and the vectors of recent images kept in RAM ([`cache`]).
//!
//! The way of an image request:
//!
//! 1. The thread that reads the body ([`crate::request::blocking`]) takes the images out of the
//!    messages: at most [`MAX_IMAGES`], each a data URL; the base64 and the size in the header of
//!    every one of them are checked, and the template counts their tokens. Nothing is decoded
//!    there, so that a large image never holds one of the [`crate::policy::READERS`].
//! 2. [`prepare::images`], on the way to the engine: the encoder is up, the queue has room, the
//!    memory of images ([`Limits::held_bytes`]) has room for the patches and vectors the headers
//!    promise; then each image decodes beside the HTTP threads, at most [`Limits::decoders`] at
//!    once and within [`Limits::decode_bytes`] of what their headers allow them to take. A client
//!    that leaves stops it between two images. Its vectors are looked for in [`VectorCache`]. A
//!    file that was decoded before ([`FileIds`]), whose vectors are still there, is not decoded
//!    again.
//! 3. The engine thread takes the request into its queue of at most `--queue` requests, the
//!    images still to encode count there, and hands those to the encoder thread
//!    ([`crate::engine_thread`]). The engine loop never waits for it: the request only enters the
//!    engine once its vectors are there, so a text request sent later may run first. The patches
//!    of an image go once its vectors exist. An image that takes longer than [`Limits::timeout`]
//!    fails every request that waits, and so does an encoder thread that ended.
//! 4. A client that leaves while its images are encoded sets their cancel flag, and the encoder
//!    stops between two of its steps.
//!
//! Without an encoder (`--no-vision`, or no card for it) images are refused with a 400, in the
//! words of a server that never took them.
pub mod budget;
pub mod cache;
pub mod card;
pub mod fake;
pub mod prepare;
pub mod setup;
pub mod source;

use crate::{
    error::ApiError,
    metrics::{ImageFailure, ImageMetrics, Metrics},
};
use budget::{Budget, Hold};
use rllm_image::PreparedImage;
use rllm_runtime::{model::FrontState, prompt_image::IMAGE_VECTOR_WIDTH, vision::Encoded};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

pub use cache::{FileIds, Known, VectorCache};
pub use fake::FakeEncoder;

/// The most images of one conversation, the earlier turns included.
pub const MAX_IMAGES: usize = 8;
/// What the vectors of recent images may take in RAM.
pub const CACHE_BYTES: usize = 256 << 20;
/// Files whose image is remembered. As many as images can be kept: the vectors of the smallest take
/// 256 KiB, 1,024 of them [`CACHE_BYTES`].
pub const FILES: usize = 1024;
/// The longest start-up waits for the encoder to load.
pub const LOAD_MOST: Duration = Duration::from_secs(600);
/// Bytes that one token of an image holds while it waits: its four patches of u8, and its vector.
pub const PATCH_BYTES_PER_TOKEN: u64 = 4 * rllm_image::PATCH_VALUES as u64;
pub const VECTOR_BYTES_PER_TOKEN: u64 = IMAGE_VECTOR_WIDTH as u64 * 2;

/// The limits of the reading of images, with the flags that set them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// What the vectors of recent images may take in RAM.
    pub cache_bytes: usize,
    /// `--image-decoders`: images decoded at once.
    pub decoders: usize,
    /// `--image-decode-mib`: what images being decoded may take at once, as their headers allow
    /// ([`rllm_image::peak_bytes`]). At least what the largest accepted image may take alone.
    pub decode_bytes: u64,
    /// `--image-ram-mib`: patches and vectors of the requests that wait or run.
    pub held_bytes: u64,
    /// `--image-timeout-s`: the longest one image may take on the encoder, and the longest a
    /// request may wait for its images while the encoder gives none: whatever the encoder is doing,
    /// no request waits for ever.
    pub timeout: Duration,
    /// The longest a load of the encoder may take: past it images are refused with a 503 until
    /// it ends, and start-up stops waiting for it.
    pub load_timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            cache_bytes: CACHE_BYTES,
            decoders: 2,
            // A PNG of Pillow's most pixels reserves 4.2 GB.
            decode_bytes: 5120 << 20,
            // 25 of the largest images (160 MiB each), three requests of eight of them.
            held_bytes: 4096 << 20,
            // Six times the 10 s of the largest image on the RTX 5070 Ti.
            timeout: Duration::from_secs(60),
            load_timeout: LOAD_MOST,
        }
    }
}

/// What turns the patches of one image into its vectors. The shape of
/// [`rllm_runtime::vision::Encoder::encode`]: the real one ([`card::CardEncoder`]) takes
/// `rllm_runtime::vision::Image { grid: [1, image.grid.h, image.grid.w], patches: &image.patches
/// }`. It is only ever called from the one thread that made it.
pub trait ImageEncoder {
    /// Writes `image.tokens()` rows of [`IMAGE_VECTOR_WIDTH`] BF16 values into `out`. Returns
    /// [`Encoded::Cancelled`] when `cancel` was set before a step; `out` is then of no use.
    fn encode(
        &mut self,
        image: &PreparedImage,
        out: &mut [u16],
        cancel: &AtomicBool,
    ) -> rllm_runtime::Result<Encoded>;
}

/// Builds the encoder on the thread that will use it, as a model is built on the engine thread:
/// once, and again after it failed or its card came back.
pub type MakeEncoder = Box<dyn FnMut() -> Result<Box<dyn ImageEncoder>, String> + Send>;

/// When the encoder may be loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// Not yet: start-up has not decided where it goes.
    Wait,
    /// Always: on the main card, or in tests.
    Always,
    /// While the front on its card is live: the second card, which it shares with the band. When
    /// the front dies the encoder lets go of the card, so that the band can come back there.
    Front,
}

impl Gate {
    fn cell(self) -> u8 {
        match self {
            Self::Wait => 0,
            Self::Always => 1,
            Self::Front => 2,
        }
    }
    fn of(cell: u8) -> Self {
        match cell {
            1 => Self::Always,
            2 => Self::Front,
            _ => Self::Wait,
        }
    }
}

/// How images are read: the encoder, the limits, and when it may load.
pub struct VisionSetup {
    pub make: MakeEncoder,
    pub limits: Limits,
    pub gate: Gate,
}

impl VisionSetup {
    /// An encoder that loads at once, with the default limits.
    pub fn new(make: MakeEncoder) -> Self {
        Self {
            make,
            limits: Limits::default(),
            gate: Gate::Always,
        }
    }
}

/// Where the encoder is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// Not loaded yet, or loading.
    Loading,
    Up,
    /// Not loaded, and why: its card is down, it failed to load, it hangs, its thread ended.
    Down(String),
}

/// What the reading of requests, the engine thread and the encoder thread share.
pub struct Vision {
    pub cache: Mutex<VectorCache>,
    /// The images of recent files.
    files: Mutex<FileIds>,
    pub counts: Arc<ImageMetrics>,
    pub limits: Limits,
    /// Places to decode, and MiB of what decoding may take ([`Limits`]).
    pub(crate) decoders: Arc<Semaphore>,
    pub(crate) decode_mib: Arc<Semaphore>,
    /// Patches and vectors of the requests that wait or run.
    pub held: Arc<Budget>,
    gate: AtomicU8,
    status: Mutex<Status>,
    /// Loads tried, also those that failed.
    attempts: AtomicU64,
    /// The image the encoder reads now.
    current: Mutex<Option<Current>>,
    /// Requests with images between [`Self::room`] and the engine thread: each holds a place in the
    /// queue while it waits to decode and decodes.
    decoding: Arc<std::sync::atomic::AtomicUsize>,
    /// When the encoder last gave something: an image read, a load ended.
    progress: Mutex<Instant>,
    /// When the load under way began, and whether it was said to be late.
    loading: Mutex<Option<(Instant, bool)>>,
    metrics: Arc<Metrics>,
    queue: usize,
}

/// A place in the queue held by a request whose images decode. Given back when dropped: once the
/// request is in the engine thread (which counts it from then on), or when it fails.
pub struct Place(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

impl std::fmt::Debug for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Place")
    }
}

impl Vision {
    pub fn new(limits: Limits, gate: Gate, metrics: Arc<Metrics>, queue: usize) -> Self {
        let counts = metrics.images.get_or_init(Arc::default).clone();
        let held = Budget::new(limits.held_bytes);
        let _ = counts.held.set(held.clone());
        Self {
            cache: Mutex::new(VectorCache::new(limits.cache_bytes)),
            files: Mutex::new(FileIds::new(FILES)),
            counts,
            decoders: Arc::new(Semaphore::new(limits.decoders.max(1))),
            decode_mib: Arc::new(Semaphore::new(mib(limits.decode_bytes) as usize)),
            held,
            limits,
            gate: AtomicU8::new(gate.cell()),
            status: Mutex::new(Status::Loading),
            attempts: AtomicU64::new(0),
            current: Mutex::new(None),
            decoding: Arc::default(),
            progress: Mutex::new(Instant::now()),
            loading: Mutex::new(None),
            metrics,
            queue,
        }
    }

    /// Requests with images that hold a place in the queue before the engine thread has them.
    pub(crate) fn decoding(&self) -> usize {
        self.decoding.load(Relaxed)
    }

    /// The encoder gave something: a request that waits for it is not waiting on a dead one.
    pub(crate) fn progressed(&self) {
        *self.progress.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
    }
    /// When the encoder last gave something, or began the image it reads now: an image within
    /// its own deadline ([`Self::overdue`]) is progress too.
    pub(crate) fn last_progress(&self) -> Instant {
        let gave = *self.progress.lock().unwrap_or_else(|e| e.into_inner());
        let current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        current.as_ref().map_or(gave, |c| gave.max(c.began))
    }

    /// The encoder thread begins a load, or has ended it.
    pub(crate) fn load_begins(&self) {
        *self.loading.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), false));
    }
    pub(crate) fn load_ends(&self) {
        *self.loading.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.progressed();
    }
    /// A load is under way that [`Self::load_overdue`] has not yet found late.
    pub(crate) fn load_watched(&self) -> bool {
        let loading = self.loading.lock().unwrap_or_else(|e| e.into_inner());
        matches!(*loading, Some((_, false)))
    }
    /// For the engine thread: once, when the load under way has taken longer than
    /// [`Limits::load_timeout`], says why. The encoder is then down until the load ends: the
    /// status is set under the lock of the load, so that a load ending meanwhile sets its own
    /// after this one.
    pub(crate) fn load_overdue(&self) -> Option<String> {
        let mut loading = self.loading.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *loading {
            Some((began, said)) if !*said && began.elapsed() > self.limits.load_timeout => {
                *said = true;
                let why = format!(
                    "the image encoder has been loading for more than {} s",
                    self.limits.load_timeout.as_secs_f64()
                );
                self.set_status(Status::Down(why.clone()));
                Some(why)
            }
            _ => None,
        }
    }

    /// The vectors of an image seen lately.
    pub fn cached(&self, id: &[u8; 32]) -> Option<Arc<[u16]>> {
        let found = self.cache.lock().unwrap_or_else(|e| e.into_inner()).get(id);
        if found.is_some() {
            self.counts.hits.fetch_add(1, Relaxed);
        }
        found
    }

    /// The image of a file decoded lately, with its vectors, if they are still kept.
    pub(crate) fn known(&self, file: &[u8; 32]) -> Option<(Known, Arc<[u16]>)> {
        let known = self
            .files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(file)?;
        Some((known, self.cached(&known.id)?))
    }

    /// `file` was decoded and holds the image `known`.
    pub(crate) fn learn(&self, file: [u8; 32], known: Known) {
        let mut files = self.files.lock().unwrap_or_else(|e| e.into_inner());
        files.insert(file, known);
    }

    pub fn keep(&self, id: [u8; 32], vectors: Arc<[u16]>) {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.insert(id, vectors);
    }

    pub fn gate(&self) -> Gate {
        Gate::of(self.gate.load(Relaxed))
    }
    /// Start-up has decided where the encoder goes.
    pub fn set_gate(&self, gate: Gate) {
        self.gate.store(gate.cell(), Relaxed);
    }

    /// Whether the encoder should be loaded now.
    pub fn wanted(&self) -> bool {
        match self.gate() {
            Gate::Wait => false,
            Gate::Always => true,
            Gate::Front => self.front() == FrontState::Live,
        }
    }

    /// The state of the front, as `/health` says it.
    pub fn front(&self) -> FrontState {
        self.metrics.front.state()
    }

    /// Waits at most `most` for the encoder to be loaded or to have failed to: for its first
    /// try, also while its gate was closed before (and said why), which is not a try.
    pub fn wait_loaded(&self, most: Duration) -> Status {
        let since = Instant::now();
        loop {
            let status = self.status();
            let tried = self.attempts.load(Relaxed) > 0 && status != Status::Loading;
            if status == Status::Up || tried || since.elapsed() > most {
                return status;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn status(&self) -> Status {
        self.status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
    pub(crate) fn set_status(&self, status: Status) {
        self.counts
            .up
            .store(u64::from(status == Status::Up), Relaxed);
        *self.status.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    /// A 503 while no encoder can take an image: text goes on.
    pub fn usable(&self) -> Result<(), ApiError> {
        let why = match self.status() {
            Status::Up => return Ok(()),
            Status::Loading => "the image encoder is loading; try again later".to_owned(),
            Status::Down(why) => format!("this server reads no images now: {why}"),
        };
        self.counts.failed(ImageFailure::Down);
        Err(ApiError::unavailable(why))
    }

    /// A place in the queue, before any image is decoded: the queue of the engine as the last step
    /// left it, and the requests with images that hold a place before the engine thread has them.
    /// The place is kept while the request waits to decode and decodes, and given back when the
    /// engine thread takes it (which counts it from then on) or it fails.
    pub fn room(&self) -> Result<Place, ApiError> {
        let full = || {
            self.counts.failed(ImageFailure::Busy);
            self.metrics.rejected.fetch_add(1, Relaxed);
            Err(rllm_runtime::engine::Rejected::QueueFull.into())
        };
        let mut held = self.decoding.load(Relaxed);
        loop {
            if self.metrics.waiting.load(Relaxed) as usize + held >= self.queue {
                return full();
            }
            match self
                .decoding
                .compare_exchange_weak(held, held + 1, Relaxed, Relaxed)
            {
                Ok(_) => return Ok(Place(self.decoding.clone())),
                Err(now) => held = now,
            }
        }
    }

    /// The encoder begins an image of the request whose flag is `cancel`.
    pub(crate) fn begin(&self, cancel: &Arc<AtomicBool>) {
        *self.current.lock().unwrap_or_else(|e| e.into_inner()) = Some(Current {
            cancel: cancel.clone(),
            began: Instant::now(),
            late: false,
        });
    }
    /// The encoder is done with its image. True when [`Self::overdue`] said it took too long:
    /// its requests have failed, and the encoder is not to be used again. Only this flag decides,
    /// under the one lock, so that the two threads never disagree.
    pub(crate) fn end(&self) -> bool {
        let current = self
            .current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let late = current.is_some_and(|c| c.late);
        if !late {
            self.progressed();
        }
        late
    }
    /// For the engine thread: once, when the image being encoded has taken longer than
    /// [`Limits::timeout`], says why. It is stopped, [`Self::end`] will say so, and the encoder
    /// is down: set under the lock of the image, so that the load that follows the end sets its
    /// status after this one.
    pub(crate) fn overdue(&self) -> Option<String> {
        let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *current {
            Some(c) if !c.late && c.began.elapsed() > self.limits.timeout => {
                c.late = true;
                c.cancel.store(true, Relaxed);
                let why = format!(
                    "the image encoder took more than {} s on one image",
                    self.limits.timeout.as_secs_f64()
                );
                self.set_status(Status::Down(why.clone()));
                Some(why)
            }
            _ => None,
        }
    }
    /// Stops the image the encoder reads, between two of its steps: its card went down.
    pub(crate) fn stop_current(&self) {
        let current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = &*current {
            c.cancel.store(true, Relaxed);
        }
    }

    /// Load attempts so far, whether they worked or not.
    pub(crate) fn tried(&self) {
        self.attempts.fetch_add(1, Relaxed);
    }
}

/// The image the encoder reads now.
struct Current {
    cancel: Arc<AtomicBool>,
    began: Instant,
    /// The engine thread failed its requests because it took too long.
    late: bool,
}

/// Whole MiB, rounded up, as the permits of the decoding count them.
pub(crate) fn mib(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20).min(u32::MAX as u64)
}

/// A decoded image and its share of the memory of images, given back with its patches.
#[derive(Debug)]
pub struct Prepared {
    pub image: PreparedImage,
    pub(crate) hold: Option<Hold>,
}

impl Prepared {
    pub fn new(image: PreparedImage) -> Self {
        Self { image, hold: None }
    }
}

impl std::ops::Deref for Prepared {
    type Target = PreparedImage;
    fn deref(&self) -> &PreparedImage {
        &self.image
    }
}

/// One image of a prompt, as the request carries it to the engine thread.
#[derive(Debug, Clone)]
pub struct Picture {
    /// The index in the prompt of its first `<|image_pad|>`.
    pub start: usize,
    /// Its grid in tokens: from the header until it is decoded, then after the EXIF turn.
    pub rows: u32,
    pub cols: u32,
    pub held: Held,
}

#[derive(Clone)]
pub enum Held {
    /// Counted from the header only (`/tokenize`, `count_tokens`): never reaches the engine.
    Counted,
    /// The file, its header read: to decode ([`prepare::images`]).
    File(Arc<[u8]>),
    /// Decoded, to be encoded.
    Encode(Arc<Prepared>),
    /// With the encoder; the engine thread keeps only its id.
    Encoding([u8; 32]),
    /// With its vectors, from the cache or the encoder.
    Ready { id: [u8; 32], vectors: Arc<[u16]> },
}

impl std::fmt::Debug for Held {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Counted => write!(f, "Counted"),
            Self::File(bytes) => write!(f, "File({} bytes)", bytes.len()),
            Self::Encode(image) => write!(f, "Encode({:?})", image.grid),
            Self::Encoding(_) => write!(f, "Encoding"),
            Self::Ready { vectors, .. } => write!(f, "Ready({} values)", vectors.len()),
        }
    }
}

impl Picture {
    pub fn tokens(&self) -> usize {
        self.rows as usize * self.cols as usize
    }

    /// Bytes of the vectors of an image of `tokens` tokens.
    pub fn vector_bytes(tokens: usize) -> usize {
        tokens * IMAGE_VECTOR_WIDTH * 2
    }

    /// The id of an image that was decoded.
    pub fn id(&self) -> Option<[u8; 32]> {
        match &self.held {
            Held::Encode(image) => Some(image.id),
            Held::Encoding(id) | Held::Ready { id, .. } => Some(*id),
            Held::Counted | Held::File(_) => None,
        }
    }
}
