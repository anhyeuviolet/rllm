//! Counters in the Prometheus text form. The `vllm:` names are the ones existing scripts read.
use rllm_runtime::governor::{SHARE_WINDOW, StallKind};
use rllm_runtime::model::{
    DraftReport, DraftStage, FrontCounters, FrontState, Graphs, PassedBy, PrefixStats,
};
use std::{
    fmt::{Display, Write},
    sync::{
        Mutex, OnceLock,
        atomic::{
            AtomicBool, AtomicU64,
            Ordering::{Acquire, Relaxed, Release},
            fence,
        },
    },
    time::Duration,
};

/// The stages of a request before its first token, each from the end of the one before, except
/// `FirstToken`, which is all of it: from the moment the server has the head of the request to
/// the first token. What lies between `Template` and `Queue` (the way to the engine thread) is in
/// none of the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Reading the JSON body and its fields, without the template.
    Parse,
    /// The chat template and the tokenizer, or the tokenizer alone for a text.
    Template,
    /// In the queue of the engine, until its session opens.
    Queue,
    /// Opening the session: the look for a kept prefix.
    Open,
    /// Reading the prompt, to the first token. What others do between its chunks is in it: the
    /// steps of those that draw, and the whole reading of prompts that go between.
    Read,
    FirstToken,
}

impl Stage {
    pub const ALL: [Self; 6] = [
        Self::Parse,
        Self::Template,
        Self::Queue,
        Self::Open,
        Self::Read,
        Self::FirstToken,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Parse => "parse",
            Self::Template => "template",
            Self::Queue => "queue",
            Self::Open => "open",
            Self::Read => "read",
            Self::FirstToken => "first_token",
        }
    }
}

/// The front: a second card that reads the first layers of a prompt. As the runtime counts it
/// ([`FrontCounters`]), without the warm-ups of the server. All zero without one.
#[derive(Default)]
pub struct FrontMetrics {
    /// The engine is the only writer. Odd while it publishes a sample.
    version: AtomicU64,
    chosen: OnceLock<(String, usize)>,
    /// 1 while it lives.
    pub up: AtomicU64,
    pub layers: AtomicU64,
    /// Prompts read through it, and the tokens it read.
    pub prompts: AtomicU64,
    pub tokens: AtomicU64,
    /// Tokens it had to take over from the kept prefixes before it could read on.
    pub seeded: AtomicU64,
    /// Prompts read on one card, and their tokens, by [`PassedBy::ALL`].
    pub passed_by: [AtomicU64; PassedBy::COUNT],
    pub passed_by_tokens: [AtomicU64; PassedBy::COUNT],
    /// Prompts that went through it and were read on to the end on one card.
    pub fell_back: AtomicU64,
    /// How long the engine thread waited for it, in nanoseconds.
    pub wait_nanos: AtomicU64,
    /// The most memory its band took on the second card, in bytes, without the driver.
    pub peer_peak: AtomicU64,
    /// KV pages of the band at its last answer; 0 without a front.
    pub kv_pages: AtomicU64,
    /// The longest single wait for a chunk, in nanoseconds.
    pub wait_longest_nanos: AtomicU64,
    /// Waits for a chunk, and of those the waits for chunk 0 and their sum in nanoseconds.
    pub waits: AtomicU64,
    pub waits_first: AtomicU64,
    pub wait_first_nanos: AtomicU64,
    /// Fronts that died while live, of those the ones that hung, and the tries to bring one back
    /// and those that worked. As the runtime counts them: no warm-up is taken off.
    pub deaths: AtomicU64,
    pub hangs: AtomicU64,
    pub revive_tries: AtomicU64,
    pub revives: AtomicU64,
    /// The one cell of the state of the front, which `rllm:front_state` and `/health` both read:
    /// its place in [`FrontState::ALL`] plus one, 0 for `off`.
    state: AtomicU64,
    /// The label that start-up decided for good, as `state`; 0 when the model decides.
    start: AtomicU64,
}

/// A label in a cell of [`FrontMetrics`]: 0 is none.
fn cell(state: Option<FrontState>) -> u64 {
    state.map_or(0, |s| {
        let at = FrontState::ALL
            .iter()
            .position(|&x| x == s)
            .expect("in ALL");
        at as u64 + 1
    })
}
fn label(cell: u64) -> Option<FrontState> {
    cell.checked_sub(1)
        .and_then(|at| FrontState::ALL.get(at as usize).copied())
}

impl FrontMetrics {
    /// The same card and band are used for every revival.
    pub(crate) fn chosen(&self, uuid: &str, layers: usize) {
        let _ = self.chosen.set((uuid.to_owned(), layers));
    }

    pub(crate) fn publish(&self, state: FrontState, now: &FrontCounters, base: &FrontCounters) {
        self.version.fetch_add(1, Relaxed);
        // Keep all field stores after the odd version and before the even one.
        fence(Release);
        self.set_state(state);
        self.set(now, base);
        self.up
            .store(u64::from(state == FrontState::Live && now.up), Relaxed);
        self.version.fetch_add(1, Release);
    }

    /// If a field came from a later sample, the acquire fence also sees the
    /// change of version. Only the reader retries, never the engine.
    fn snapshot<T>(&self, mut read: impl FnMut() -> T) -> T {
        loop {
            let before = self.version.load(Acquire);
            if before.is_multiple_of(2) {
                let sample = read();
                fence(Acquire);
                if before == self.version.load(Relaxed) {
                    return sample;
                }
            }
            std::hint::spin_loop();
        }
    }

    /// What the front counts `now`, less what its warm-ups counted, `base`. The gauges as they
    /// are.
    pub fn set(&self, now: &FrontCounters, base: &FrontCounters) {
        let put = |to: &AtomicU64, now: u64, base: u64| to.store(now.saturating_sub(base), Relaxed);
        self.up.store(u64::from(now.up), Relaxed);
        self.layers.store(now.layers as u64, Relaxed);
        self.peer_peak.fetch_max(now.band_peak_bytes, Relaxed);
        put(&self.prompts, now.prompts, base.prompts);
        put(&self.tokens, now.tokens, base.tokens);
        put(&self.seeded, now.seeded_tokens, base.seeded_tokens);
        put(&self.fell_back, now.fell_back, base.fell_back);
        let nanos = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        put(&self.wait_nanos, nanos(now.wait), nanos(base.wait));
        for i in 0..PassedBy::ALL.len() {
            put(&self.passed_by[i], now.passed_by[i], base.passed_by[i]);
            let tokens = (now.passed_by_tokens[i], base.passed_by_tokens[i]);
            put(&self.passed_by_tokens[i], tokens.0, tokens.1);
        }
        self.kv_pages.store(now.band_kv_pages as u64, Relaxed);
        // The runtime puts back the longest wait from before each warm-up.
        self.wait_longest_nanos
            .store(nanos(now.wait_longest), Relaxed);
        put(&self.waits, now.waits, base.waits);
        put(&self.waits_first, now.waits_first, base.waits_first);
        put(
            &self.wait_first_nanos,
            nanos(now.wait_first),
            nanos(base.wait_first),
        );
        for (to, now) in [
            (&self.deaths, now.deaths),
            (&self.hangs, now.hangs),
            (&self.revive_tries, now.revive_tries),
            (&self.revives, now.revives),
        ] {
            to.store(now, Relaxed);
        }
    }

    /// The state of the front now, `off` until anyone says otherwise.
    pub fn state(&self) -> FrontState {
        self.snapshot(|| label(self.state.load(Relaxed)).unwrap_or(FrontState::Off))
    }
    pub fn set_state(&self, state: FrontState) {
        self.state.store(cell(Some(state)), Relaxed);
    }
    /// What start-up decided for good: a server that reads on one card. Also the state from now
    /// on.
    pub fn set_start(&self, state: FrontState) {
        self.start.store(cell(Some(state)), Relaxed);
        self.set_state(state);
    }
    pub fn start(&self) -> Option<FrontState> {
        label(self.start.load(Relaxed))
    }
}

/// Why a request with images failed, for `rllm:image_failures_total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFailure {
    /// A file that does not decode, or that the limits refuse: a 400.
    File,
    /// The memory of images or the decoders were full: a 429.
    Busy,
    /// No encoder to read it: still loading, unloaded with its card, or failed to load. A 503.
    Down,
    /// The encoder failed on it or panicked; it is loaded again.
    Encoder,
    /// The encoder took longer than `--image-timeout-s` on one image.
    Timeout,
    /// The thread of the encoder ended.
    Stopped,
}

impl ImageFailure {
    pub const ALL: [Self; 6] = [
        Self::File,
        Self::Busy,
        Self::Down,
        Self::Encoder,
        Self::Timeout,
        Self::Stopped,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Busy => "busy",
            Self::Down => "down",
            Self::Encoder => "encoder",
            Self::Timeout => "timeout",
            Self::Stopped => "stopped",
        }
    }
}

/// What became of images. Shown only by a server with an image encoder, so that `/metrics` of
/// `--no-vision` says nothing of images.
#[derive(Debug, Default)]
pub struct ImageMetrics {
    /// Requests with images that were read for an answer, and their images.
    pub requests: AtomicU64,
    pub images: AtomicU64,
    /// Images decoded from their files, and those being decoded now.
    pub decoded: AtomicU64,
    pub decoding: AtomicU64,
    /// Images the encoder turned into vectors, and the seconds it took them.
    pub encoded: AtomicU64,
    pub encode_nanos: AtomicU64,
    /// Images whose vectors came from the cache instead.
    pub hits: AtomicU64,
    /// Images whose encoding was stopped because their client left.
    pub cancelled: AtomicU64,
    /// Requests by [`ImageFailure::ALL`].
    pub failures: [AtomicU64; 6],
    /// Requests that wait for the vectors of their images now.
    pub waiting: AtomicU64,
    /// The patches and vectors that requests hold now.
    pub held: OnceLock<std::sync::Arc<crate::vision::budget::Budget>>,
    /// 1 while the encoder is loaded, and how often it was loaded.
    pub up: AtomicU64,
    pub loads: AtomicU64,
}

impl ImageMetrics {
    pub fn failed(&self, why: ImageFailure) {
        let at = ImageFailure::ALL.iter().position(|&w| w == why);
        self.failures[at.expect("in ALL")].fetch_add(1, Relaxed);
    }
    pub fn failures(&self, why: ImageFailure) -> u64 {
        let at = ImageFailure::ALL.iter().position(|&w| w == why);
        self.failures[at.expect("in ALL")].load(Relaxed)
    }

    fn render(&self, out: &mut String, model: &str) {
        let labels = format!("engine=\"0\",model_name=\"{model}\"");
        let mut put = |name: &str, kind: &str, value: &dyn Display| {
            let _ = writeln!(out, "# TYPE {name} {kind}\n{name}{{{labels}}} {value}");
        };
        let load = |n: &AtomicU64| n.load(Relaxed);
        for (name, kind, value) in [
            ("rllm:image_requests_total", "counter", &self.requests),
            ("rllm:images_total", "counter", &self.images),
            ("rllm:images_decoded_total", "counter", &self.decoded),
            ("rllm:images_decoding", "gauge", &self.decoding),
            ("rllm:images_encoded_total", "counter", &self.encoded),
            ("rllm:image_cache_hits_total", "counter", &self.hits),
            ("rllm:images_cancelled_total", "counter", &self.cancelled),
            ("rllm:image_requests_waiting", "gauge", &self.waiting),
            ("rllm:image_encoder_up", "gauge", &self.up),
            ("rllm:image_encoder_loads_total", "counter", &self.loads),
        ] {
            put(name, kind, &load(value));
        }
        let held = self.held.get().map_or(0, |budget| budget.held());
        put("rllm:image_memory_bytes", "gauge", &held);
        let seconds = load(&self.encode_nanos) as f64 / 1e9;
        put("rllm:image_encode_seconds_total", "counter", &seconds);
        let _ = writeln!(out, "# TYPE rllm:image_failures_total counter");
        for (why, value) in ImageFailure::ALL.iter().zip(&self.failures) {
            let _ = writeln!(
                out,
                "rllm:image_failures_total{{{labels},kind=\"{}\"}} {}",
                why.name(),
                load(value)
            );
        }
    }
}

#[derive(Default)]
pub struct Metrics {
    /// Set once by a server with an image encoder.
    pub images: OnceLock<std::sync::Arc<ImageMetrics>>,
    pub running: AtomicU64,
    pub waiting: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub generated_tokens: AtomicU64,
    pub finished: AtomicU64,
    pub failed: AtomicU64,
    pub cancelled: AtomicU64,
    pub rejected: AtomicU64,
    pub ignored_fields: AtomicU64,
    /// Prompts that were read ahead of one that came before them and waited, those that were read
    /// between two chunks of another, and the longest that one prompt waited or stood still for such
    /// others (`rllm_runtime::engine::Passes`).
    pub ahead: AtomicU64,
    pub between: AtomicU64,
    pub held_up_nanos: AtomicU64,
    /// Whether the engine still reads prompts between two chunks of another.
    pub may_between: AtomicBool,
    /// Further rounds that answers to such prompts drew before the next chunk of another, and how
    /// many tokens of an answer may be drawn so now (`--between-answer-tokens`).
    pub between_answer_rounds: AtomicU64,
    pub between_answer_tokens: AtomicU64,
    /// Requests whose answers had to have a form ([`crate::constrain`]). Shown from the first on.
    pub formed: AtomicU64,
    /// Steps in which such an answer had less to choose from than its form allows, because all of
    /// it was too much work ([`rllm_text::constrain::Matcher::cut`]). Shown from the first on.
    pub form_cuts: AtomicU64,
    /// Steps after which such an answer could not take some ways of its form any more
    /// ([`rllm_text::constrain::Matcher::lost`]). Shown from the first on.
    pub form_lost: AtomicU64,
    /// Answers with something of [`crate::extras::Extras`]. Shown from the first on.
    pub extras: AtomicU64,
    /// Set where the model cannot steer draws after all: requests that need it get a 503, and
    /// all others are served ([`crate::constrain::prepared`]).
    pub unsteered: OnceLock<()>,
    /// As `Model::kv_pages`. The thread of the model writes them after every step.
    pub kv_pages: [AtomicU64; 4],
    /// None while nothing is kept.
    pub prefixes: Mutex<Option<PrefixStats>>,
    /// None without the MTP layer.
    pub drafts: Mutex<Option<DraftReport>>,
    /// Requests that asked for no drafts with `x-rllm-mtp: off`. Shown only with the layer.
    pub mtp_off: AtomicU64,
    pub front: FrontMetrics,
    /// Nanoseconds and requests by [`Stage::ALL`].
    pub stage_nanos: [AtomicU64; 6],
    pub stage_count: [AtomicU64; 6],
}

impl Metrics {
    /// One request spent `took` in `stage`.
    pub fn stage(&self, stage: Stage, took: Duration) {
        let at = Stage::ALL.iter().position(|&s| s == stage).expect("in ALL");
        let nanos = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        self.stage_nanos[at].fetch_add(nanos, Relaxed);
        self.stage_count[at].fetch_add(1, Relaxed);
    }

    pub fn render(&self, model: &str) -> String {
        let mut out = String::new();
        self.render_into(&mut out, model);
        if let Some(images) = self.images.get() {
            images.render(&mut out, model);
        }
        let start = out.len();
        self.front.snapshot(|| {
            out.truncate(start);
            self.render_front(&mut out, model);
        });
        self.render_drafts(&mut out, model);
        out
    }

    /// The drafts of the MTP layer, after everything else, and only with one. Three counters have
    /// `draft` in their names: rounds, drafted tokens and right ones, which tools match on as they
    /// match those of vLLM (`tools/target/ref/spec_counts.py`). No other counter does, and the one
    /// by position says so.
    fn render_drafts(&self, out: &mut String, model: &str) {
        let report = self
            .drafts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some(DraftReport {
            stats,
            graphs,
            pages,
            scales,
            stall,
        }) = report
        else {
            return;
        };
        let labels = format!("engine=\"0\",model_name=\"{model}\"");
        let mut put = |name: &str, kind: &str, lines: &[(Option<(&str, String)>, u64)]| {
            let _ = writeln!(out, "# TYPE {name} {kind}");
            for (label, value) in lines {
                let _ = match label {
                    None => writeln!(out, "{name}{{{labels}}} {value}"),
                    Some((key, what)) => {
                        writeln!(out, "{name}{{{labels},{key}=\"{what}\"}} {value}")
                    }
                };
            }
        };
        let one = |value: u64| [(None, value)];
        put("rllm:draft_rounds_total", "counter", &one(stats.rounds));
        put("rllm:draft_tokens_total", "counter", &one(stats.drafted));
        put(
            "rllm:draft_accepted_tokens_total",
            "counter",
            &one(stats.accepted),
        );
        let by = |key: &'static str, values: &[u64]| -> Vec<(Option<(&str, String)>, u64)> {
            let lines = values.iter().enumerate();
            lines
                .map(|(i, &n)| (Some((key, i.to_string())), n))
                .collect()
        };
        put(
            "rllm:draft_accepted_per_position_total",
            "counter",
            &by("position", &stats.accepted_at),
        );
        put("rllm:mtp_steps_total", "counter", &one(stats.steps));
        put("rllm:mtp_plain_steps_total", "counter", &one(stats.plain));
        // Rounds in which the governor left at depth 0 a session that could draft, and of those
        // the rounds in which it left every such one there; rounds in which a session drafted one
        // token to look after so many held them all; rounds beside the reading of a prompt.
        put("rllm:mtp_held_rounds_total", "counter", &one(stats.held));
        put(
            "rllm:mtp_held_all_rounds_total",
            "counter",
            &one(stats.held_all),
        );
        put("rllm:mtp_look_rounds_total", "counter", &one(stats.looks));
        // Episodes of a stall, each once, by kind: runs of more than `STALL` rounds outside a read
        // in which a session could draft and none did, and windows of `SHARE_WINDOW` such rounds
        // that the share held back by the scales against the tables rose to `SHARE_HIGH` in. The
        // rounds of the run now, and of the longest so far; the share of the last whole window.
        let stalls = [
            (StallKind::Run, stall.episodes),
            (StallKind::Share, stall.shares),
        ];
        let stalls: Vec<_> = (stalls.iter())
            .map(|&(kind, n)| (Some(("kind", kind.name().to_string())), n))
            .collect();
        put("rllm:mtp_stall_episodes_total", "counter", &stalls);
        put("rllm:mtp_stall_rounds", "gauge", &one(stall.rounds));
        put("rllm:mtp_stall_longest_rounds", "gauge", &one(stall.most));
        put(
            "rllm:mtp_reading_rounds_total",
            "counter",
            &one(stats.reading),
        );
        put(
            "rllm:mtp_depth_total",
            "counter",
            &by("depth", &stats.depths),
        );
        put(
            "rllm:mtp_catch_up_rows_total",
            "counter",
            &one(stats.caught_up),
        );
        put("rllm:mtp_sessions_total", "counter", &one(stats.sessions));
        put(
            "rllm:mtp_sessions_without_total",
            "counter",
            &one(stats.without),
        );
        let faults: Vec<_> = DraftStage::ALL
            .iter()
            .zip(stats.faults)
            .map(|(stage, n)| (Some(("stage", stage.name().to_string())), n))
            .collect();
        put("rllm:mtp_faults_total", "counter", &faults);
        put(
            "rllm:mtp_sessions_no_room_total",
            "counter",
            &one(stats.no_room),
        );
        put(
            "rllm:mtp_requests_off_total",
            "counter",
            &one(self.mtp_off.load(Relaxed)),
        );
        let kinds = [
            ("plain", graphs.plain),
            ("kept", graphs.kept),
            ("window", graphs.windows),
            ("commit", graphs.commits),
            ("draft", graphs.drafts),
        ];
        let of = |value: fn(&Graphs) -> u64| -> Vec<(Option<(&str, String)>, u64)> {
            let lines = kinds.iter();
            lines
                .map(|(name, g)| (Some(("kind", name.to_string())), value(g)))
                .collect()
        };
        put("rllm:mtp_graphs", "gauge", &of(|g| g.held as u64));
        // The most they held: one recorded after another went says about 0 of the same memory.
        put(
            "rllm:mtp_graph_bytes",
            "gauge",
            &of(|g| g.most_bytes.max(g.bytes) as u64),
        );
        put(
            "rllm:mtp_graphs_recorded_total",
            "counter",
            &of(|g| g.recorded),
        );
        put(
            "rllm:mtp_graphs_evicted_total",
            "counter",
            &of(|g| g.evicted),
        );
        let d = graphs.drafts;
        let count = |name: &str, n: u64| (Some(("kind", name.to_string())), n);
        let [used, reserved, peak, total] = pages.map(|n| n as u64);
        put("rllm:mtp_kv_pages_used", "gauge", &one(used));
        put("rllm:mtp_kv_pages_reserved", "gauge", &one(reserved));
        put("rllm:mtp_kv_pages_peak", "gauge", &one(peak));
        put("rllm:mtp_kv_pages_total", "gauge", &one(total));
        put(
            "rllm:mtp_graphs_unrecorded_total",
            "counter",
            &[count("draft", d.unrecorded)],
        );
        for (name, time) in [
            ("rllm:mtp_catch_up_seconds_total", stats.catch_up_time),
            ("rllm:mtp_guess_seconds_total", stats.guess_time),
            ("rllm:mtp_round_seconds_total", stats.round_time),
            // What rounds beside a read waited at their start for the card to end the chunk
            // read before them.
            ("rllm:mtp_read_wait_seconds_total", stats.read_wait),
        ] {
            let _ = writeln!(
                out,
                "# TYPE {name} counter\n{name}{{{labels}}} {}",
                time.as_secs_f64()
            );
        }
        // What the governor goes by now. Not `draft` in a name: tools take every name with it for a
        // counter of drafts (`tools/target/ref/spec_counts.py`), gauges too.
        for (name, scale) in [
            ("rllm:mtp_scale_pace", scales.pace),
            ("rllm:mtp_scale_guess", scales.draft),
            ("rllm:mtp_scale_plain", scales.plain),
        ] {
            let _ = writeln!(out, "# TYPE {name} gauge\n{name}{{{labels}}} {scale}");
        }
        // The share of the rounds of the last whole window of a stall held back by the scales
        // against the tables, from 0 to 1.
        let name = "rllm:mtp_stall_share";
        let share = stall.share as f64 / SHARE_WINDOW as f64;
        let _ = writeln!(out, "# TYPE {name} gauge\n{name}{{{labels}}} {share}");
        let name = "rllm:mtp_graph_recording_seconds_total";
        let _ = writeln!(out, "# TYPE {name} counter");
        for (kind, g) in kinds {
            let seconds = g.recording.as_secs_f64();
            let _ = writeln!(out, "{name}{{{labels},kind=\"{kind}\"}} {seconds}");
        }
    }

    /// Every line from before the front, unchanged.
    fn render_into(&self, out: &mut String, model: &str) {
        let name = "rllm:prompt_held_up_seconds_max";
        let _ = writeln!(
            out,
            "# HELP {name} The longest that one prompt was held up by others, all of them together: \
             while it waited, by those read ahead of it, and while it was being read, by those read \
             between two of its chunks. Its own reading is slower too while they draw; that is not in it."
        );
        let longest = self.held_up_nanos.load(Relaxed) as f64 / 1e9;
        let _ = write!(
            out,
            "# TYPE {name} gauge\n{name}{{engine=\"0\",model_name=\"{model}\"}} {longest}\n"
        );
        let name = "rllm:read_between_enabled";
        let _ = writeln!(
            out,
            "# HELP {name} 1 while a short prompt may be read between two chunks of a long one, 0 \
             with another --read-order. It goes from 1 to 0 when three such prompts in a row \
             failed before their first token, and stays there until the server is started again."
        );
        let may = u64::from(self.may_between.load(Relaxed));
        let _ = write!(
            out,
            "# TYPE {name} gauge\n{name}{{engine=\"0\",model_name=\"{model}\"}} {may}\n"
        );
        let name = "rllm:between_answer_tokens";
        let _ = writeln!(
            out,
            "# HELP {name} An answer whose prompt was read between two chunks of a long one is drawn \
             ahead of the next chunks until it has so many tokens (--between-answer-tokens). 0 while \
             no prompt may be read so."
        );
        let tokens = self.between_answer_tokens.load(Relaxed);
        let _ = write!(
            out,
            "# TYPE {name} gauge\n{name}{{engine=\"0\",model_name=\"{model}\"}} {tokens}\n"
        );
        let mut put = |name: &str, kind: &str, value: &dyn Display| {
            let _ = write!(
                out,
                "# TYPE {name} {kind}\n{name}{{engine=\"0\",model_name=\"{model}\"}} {value}\n"
            );
        };
        for (name, kind, value) in [
            ("vllm:num_requests_running", "gauge", &self.running),
            ("vllm:num_requests_waiting", "gauge", &self.waiting),
            // A request keeps the memory it starts with, so there never are any.
            ("vllm:num_preemptions_total", "counter", &AtomicU64::new(0)),
            ("rllm:prompt_tokens_total", "counter", &self.prompt_tokens),
            ("rllm:cached_tokens_total", "counter", &self.cached_tokens),
            (
                "rllm:generated_tokens_total",
                "counter",
                &self.generated_tokens,
            ),
            ("rllm:requests_finished_total", "counter", &self.finished),
            ("rllm:requests_failed_total", "counter", &self.failed),
            ("rllm:requests_cancelled_total", "counter", &self.cancelled),
            ("rllm:requests_rejected_total", "counter", &self.rejected),
            ("rllm:ignored_fields_total", "counter", &self.ignored_fields),
            ("rllm:prompts_read_ahead_total", "counter", &self.ahead),
            ("rllm:prompts_read_between_total", "counter", &self.between),
            (
                "rllm:between_answer_rounds_total",
                "counter",
                &self.between_answer_rounds,
            ),
        ] {
            put(name, kind, &value.load(Relaxed));
        }
        let [used, reserved, peak, total] = self.kv_pages.each_ref().map(|n| n.load(Relaxed));
        // The share that is written, from 0 to 1. What requests may still grow into is in
        // `rllm:kv_pages_reserved`.
        let share = used as f64 / total.max(1) as f64;
        put("vllm:kv_cache_usage_perc", "gauge", &share);
        put("rllm:kv_pages_used", "gauge", &used);
        put("rllm:kv_pages_reserved", "gauge", &reserved);
        put("rllm:kv_pages_peak", "gauge", &peak);
        put("rllm:kv_pages_total", "gauge", &total);
        let prefixes = *self.prefixes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = prefixes {
            let count = |n: usize| n as u64;
            for (name, kind, value) in [
                ("bytes", "gauge", count(p.store.bytes)),
                ("cap_bytes", "gauge", count(p.store.cap)),
                ("blocks", "gauge", count(p.store.blocks)),
                ("snapshots", "gauge", count(p.store.snapshots)),
                ("prompts_total", "counter", p.prompts),
                ("hits_total", "counter", p.hits),
                ("hit_tokens_total", "counter", p.hit_tokens),
                ("cut_short_total", "counter", p.cut_short),
                ("failed", "gauge", u64::from(p.failed)),
            ] {
                put(&format!("rllm:prefix_cache_{name}"), kind, &value);
            }
        }
        for (name, count) in [
            ("rllm:formed_requests_total", &self.formed),
            ("rllm:form_cuts_total", &self.form_cuts),
            ("rllm:form_ways_lost_total", &self.form_lost),
            ("rllm:extras_requests_total", &self.extras),
        ] {
            match count.load(Relaxed) {
                0 => {}
                n => put(name, "counter", &n),
            }
        }
    }

    /// The front and the stages of a request, after everything else. Present also without a
    /// front, with `rllm:front_up 0`.
    fn render_front(&self, out: &mut String, model: &str) {
        if let Some((uuid, layers)) = self.front.chosen.get()
            && self.front.layers.load(Relaxed) > 0
        {
            let _ = writeln!(
                out,
                "# TYPE rllm:front_info gauge\nrllm:front_info{{uuid=\"{uuid}\",layers=\"{layers}\"}} 1"
            );
        }
        let labels = format!("engine=\"0\",model_name=\"{model}\"");
        let mut put = |name: &str, kind: &str, lines: &[Line<'_>]| {
            let _ = writeln!(out, "# TYPE {name} {kind}");
            for (label, value) in lines {
                let _ = match label {
                    None => writeln!(out, "{name}{{{labels}}} {value}"),
                    Some((key, what)) => {
                        writeln!(out, "{name}{{{labels},{key}=\"{what}\"}} {value}")
                    }
                };
            }
        };
        let f = &self.front;
        let load = |n: &AtomicU64| n.load(Relaxed);
        let seconds = |nanos: u64| nanos as f64 / 1e9;
        for (name, kind, value) in [
            ("rllm:front_up", "gauge", load(&f.up)),
            ("rllm:front_layers", "gauge", load(&f.layers)),
            ("rllm:front_prompts_total", "counter", load(&f.prompts)),
            ("rllm:front_tokens_total", "counter", load(&f.tokens)),
            ("rllm:front_seeded_tokens_total", "counter", load(&f.seeded)),
        ] {
            put(name, kind, &[(None, &value)]);
        }
        for (name, counts) in [
            ("rllm:front_passed_by_total", &f.passed_by),
            ("rllm:front_passed_by_tokens_total", &f.passed_by_tokens),
        ] {
            let values = counts.each_ref().map(load);
            let lines: Vec<Line<'_>> = PassedBy::ALL
                .iter()
                .zip(&values)
                .map(|(why, value)| (Some(("why", why.name())), value as &dyn Display))
                .collect();
            put(name, "counter", &lines);
        }
        put(
            "rllm:front_fell_back_total",
            "counter",
            &[(None, &load(&f.fell_back))],
        );
        let wait = seconds(load(&f.wait_nanos));
        put("rllm:front_wait_seconds_total", "counter", &[(None, &wait)]);
        put(
            "rllm:front_peer_peak_bytes",
            "gauge",
            &[(None, &load(&f.peer_peak))],
        );
        let now = f.state();
        let states = FrontState::ALL.map(|s| u64::from(s == now));
        let lines: Vec<Line<'_>> = FrontState::ALL
            .iter()
            .zip(&states)
            .map(|(s, value)| (Some(("state", s.name())), value as &dyn Display))
            .collect();
        put("rllm:front_state", "gauge", &lines);
        put(
            "rllm:front_kv_pages_used",
            "gauge",
            &[(None, &load(&f.kv_pages))],
        );
        let longest = seconds(load(&f.wait_longest_nanos));
        put(
            "rllm:front_wait_longest_seconds",
            "gauge",
            &[(None, &longest)],
        );
        put(
            "rllm:front_waits_total",
            "counter",
            &[(None, &load(&f.waits))],
        );
        let first = seconds(load(&f.wait_first_nanos));
        put(
            "rllm:front_wait_first_seconds_total",
            "counter",
            &[(None, &first)],
        );
        for (name, value) in [
            ("rllm:front_waits_first_total", &f.waits_first),
            ("rllm:front_deaths_total", &f.deaths),
            ("rllm:front_hangs_total", &f.hangs),
            ("rllm:front_revive_tries_total", &f.revive_tries),
            ("rllm:front_revives_total", &f.revives),
        ] {
            put(name, "counter", &[(None, &load(value))]);
        }
        let nanos = self.stage_nanos.each_ref().map(|n| seconds(load(n)));
        let count = self.stage_count.each_ref().map(load);
        for (name, values) in [
            (
                "rllm:request_stage_seconds_total",
                nanos.each_ref().map(|v| v as &dyn Display),
            ),
            (
                "rllm:request_stage_seconds_count",
                count.each_ref().map(|v| v as &dyn Display),
            ),
        ] {
            let lines: Vec<Line<'_>> = Stage::ALL
                .iter()
                .zip(values)
                .map(|(stage, value)| (Some(("stage", stage.label())), value))
                .collect();
            put(name, "counter", &lines);
        }
    }
}

/// One line of a number: its label, if any, as name and value, and its value.
type Line<'a> = (Option<(&'a str, &'a str)>, &'a dyn Display);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scrape_uses_one_sample_even_when_the_front_changes() {
        let metrics = Metrics::default();
        let base = FrontCounters::default();
        let live = FrontCounters {
            up: true,
            ..FrontCounters::default()
        };
        let hung = FrontCounters {
            hangs: 1,
            deaths: 1,
            ..FrontCounters::default()
        };
        metrics.front.publish(FrontState::Live, &live, &base);
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                while !stop.load(Relaxed) {
                    metrics.front.publish(FrontState::Hung, &hung, &base);
                    std::thread::sleep(Duration::from_micros(100));
                    metrics.front.publish(FrontState::Live, &live, &base);
                    std::thread::sleep(Duration::from_micros(100));
                }
            });
            let mixed = (0..500).find_map(|_| {
                let text = metrics.render("m");
                let one = |name: &str| {
                    text.lines()
                        .any(|l| l.starts_with(name) && l.ends_with(" 1"))
                };
                let hung = text.contains("state=\"hung\"} 1");
                (one("rllm:front_up{") == hung
                    || one("rllm:front_hangs_total{") != hung
                    || one("rllm:front_deaths_total{") != hung)
                    .then_some(text)
            });
            stop.store(true, Relaxed);
            writer.join().unwrap();
            assert!(mixed.is_none(), "{mixed:?}");
        });
    }

    #[test]
    fn the_chosen_card_is_named_only_with_a_front() {
        let m = Metrics::default();
        let now = FrontCounters {
            layers: 10,
            up: true,
            ..FrontCounters::default()
        };
        assert!(!m.render("m").contains("front_info"));
        m.front.chosen("GPU-b", 10);
        m.front
            .publish(FrontState::Live, &now, &FrontCounters::default());
        assert!(
            m.render("m")
                .lines()
                .any(|l| l == "rllm:front_info{uuid=\"GPU-b\",layers=\"10\"} 1")
        );
        m.front.publish(
            FrontState::Dead,
            &FrontCounters::default(),
            &FrontCounters::default(),
        );
        assert!(!m.render("m").contains("front_info"));
    }

    #[test]
    fn the_use_of_the_kv_is_a_share_and_not_a_percentage() {
        let share = |used: u64, total: u64| {
            let metrics = Metrics {
                kv_pages: [used, total, total, total].map(AtomicU64::new),
                ..Metrics::default()
            };
            let text = metrics.render("m");
            let line = text
                .lines()
                .find_map(|l| l.strip_prefix("vllm:kv_cache_usage_perc{"));
            line.unwrap().rsplit(' ').next().unwrap().parse()
        };
        assert_eq!(share(0, 0), Ok(0.));
        assert_eq!(share(0, 400), Ok(0.));
        assert_eq!(share(100, 400), Ok(0.25));
        assert_eq!(share(400, 400), Ok(1.));
    }

    #[test]
    fn labelled_numbers_have_one_type_line_and_one_line_a_label() {
        let metrics = Metrics::default();
        let off = PassedBy::Off as usize;
        let mut base = FrontCounters::default();
        base.passed_by[off] = 1;
        base.passed_by_tokens[off] = 500;
        let mut now = base.clone();
        now.passed_by[off] += 2;
        now.passed_by_tokens[off] += 7000 + 3000;
        metrics.front.set(&now, &base);
        metrics.stage(Stage::Read, Duration::from_millis(1500));
        let text = metrics.render("m");
        let lines: Vec<&str> = text.lines().collect();
        let at = |line: &str| lines.iter().position(|l| *l == line);
        let off = "rllm:front_passed_by_total{engine=\"0\",model_name=\"m\",why=\"off\"} 2";
        let tokens =
            "rllm:front_passed_by_tokens_total{engine=\"0\",model_name=\"m\",why=\"off\"} 10000";
        let read =
            "rllm:request_stage_seconds_total{engine=\"0\",model_name=\"m\",stage=\"read\"} 1.5";
        let count =
            "rllm:request_stage_seconds_count{engine=\"0\",model_name=\"m\",stage=\"read\"} 1";
        for line in [off, tokens, read, count] {
            assert!(at(line).is_some(), "{line} in\n{text}");
        }
        let typed = at("# TYPE rllm:front_passed_by_total counter").unwrap();
        let labels: Vec<&str> = lines[typed + 1..typed + 1 + PassedBy::ALL.len()]
            .iter()
            .map(|l| l.split("why=\"").nth(1).unwrap().split('"').next().unwrap())
            .collect();
        assert_eq!(labels, PassedBy::ALL.map(PassedBy::name));
        // The tools know it by this name.
        assert_eq!(labels.last(), Some(&"between"));
        // Every name has its type once.
        let types: Vec<&&str> = lines.iter().filter(|l| l.starts_with("# TYPE ")).collect();
        let mut names: Vec<&str> = types.iter().map(|l| l.split(' ').nth(2).unwrap()).collect();
        let all = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all);
        // What came before the front is where it was: first, and unchanged.
        let before = Metrics::default();
        let mut old = String::new();
        before.render_into(&mut old, "m");
        assert!(before.render("m").starts_with(&old));
        assert!(old.ends_with("rllm:kv_pages_total{engine=\"0\",model_name=\"m\"} 0\n"));
    }

    /// The lines of the front as `tools/target/ref/front_metrics.py` reads them.
    #[test]
    fn the_lines_of_the_front_carry_the_labels_of_every_line() {
        let metrics = Metrics::default();
        let mut now = FrontCounters {
            up: true,
            prompts: 6,
            ..FrontCounters::default()
        };
        now.passed_by[PassedBy::Short as usize] = 2;
        now.passed_by[PassedBy::RestoredShort as usize] = 1;
        now.passed_by[PassedBy::Off as usize] = 2;
        metrics.front.set(&now, &FrontCounters::default());
        let text = metrics.render("m");
        for line in [
            "rllm:front_up{engine=\"0\",model_name=\"m\"} 1",
            "rllm:front_prompts_total{engine=\"0\",model_name=\"m\"} 6",
            "rllm:front_passed_by_total{engine=\"0\",model_name=\"m\",why=\"short\"} 2",
            "rllm:front_passed_by_total{engine=\"0\",model_name=\"m\",why=\"restored_short\"} 1",
        ] {
            assert!(text.lines().any(|l| l == line), "{line} in\n{text}");
        }
    }

    /// The nine lines of the state in the order of `FrontState::ALL`, one of them 1; `off` until
    /// anyone says otherwise; a label that start-up decided stays.
    #[test]
    fn the_state_of_the_front_is_one_line_at_1_of_nine() {
        let metrics = Metrics::default();
        let at_1 = |m: &Metrics| {
            let text = m.render("m");
            let lines: Vec<(String, String)> = text
                .lines()
                .filter_map(|l| l.strip_prefix("rllm:front_state{engine=\"0\",model_name=\"m\","))
                .map(|l| {
                    let (label, value) = l.split_once("} ").unwrap();
                    (label.to_string(), value.to_string())
                })
                .collect();
            let labels: Vec<String> = FrontState::ALL
                .iter()
                .map(|s| format!("state=\"{}\"", s.name()))
                .collect();
            assert_eq!(
                lines.iter().map(|l| &l.0).collect::<Vec<_>>(),
                labels.iter().collect::<Vec<_>>()
            );
            let on: Vec<&(String, String)> = lines.iter().filter(|l| l.1 != "0").collect();
            assert_eq!(on.len(), 1, "{lines:?}");
            assert_eq!(on[0].1, "1");
            on[0].0.clone()
        };
        assert_eq!(at_1(&metrics), "state=\"off\"");
        assert_eq!(metrics.front.start(), None);
        for state in FrontState::ALL {
            metrics.front.set_state(state);
            assert_eq!(metrics.front.state(), state);
            assert_eq!(at_1(&metrics), format!("state=\"{}\"", state.name()));
        }
        metrics.front.set_start(FrontState::Absent);
        assert_eq!(metrics.front.start(), Some(FrontState::Absent));
        assert_eq!(at_1(&metrics), "state=\"absent\"");
    }

    /// The counters of the waits lose what the warm-ups counted; the longest wait, the pages, the
    /// deaths and the tries are as the runtime says.
    #[test]
    fn the_new_numbers_of_the_front_are_what_the_runtime_counts_less_the_warm_ups() {
        let metrics = Metrics::default();
        let base = FrontCounters {
            waits: 3,
            waits_first: 1,
            wait_first: Duration::from_millis(40),
            wait: Duration::from_millis(90),
            ..FrontCounters::default()
        };
        let now = FrontCounters {
            up: true,
            waits: 10,
            waits_first: 3,
            wait_first: Duration::from_millis(140),
            wait: Duration::from_millis(1090),
            wait_longest: Duration::from_millis(250),
            band_kv_pages: 270,
            deaths: 2,
            hangs: 1,
            revive_tries: 3,
            revives: 1,
            ..FrontCounters::default()
        };
        metrics.front.set(&now, &base);
        let text = metrics.render("m");
        for (name, value) in [
            ("rllm:front_kv_pages_used", "270"),
            ("rllm:front_wait_longest_seconds", "0.25"),
            ("rllm:front_waits_total", "7"),
            ("rllm:front_wait_first_seconds_total", "0.1"),
            ("rllm:front_waits_first_total", "2"),
            ("rllm:front_wait_seconds_total", "1"),
            ("rllm:front_deaths_total", "2"),
            ("rllm:front_hangs_total", "1"),
            ("rllm:front_revive_tries_total", "3"),
            ("rllm:front_revives_total", "1"),
        ] {
            let line = format!("{name}{{engine=\"0\",model_name=\"m\"}} {value}");
            assert!(text.lines().any(|l| l == line), "{line} in\n{text}");
        }
    }

    /// The kind of drafting counter that `tools/target/ref/spec_counts.py` takes a name for, by
    /// the same rules: rounds, drafted or accepted, or none.
    fn spec_kind(name: &str) -> Option<&'static str> {
        let low = name.to_lowercase();
        let not_a_count = [
            "rate", "ratio", "time", "latency", "seconds", "length", "mean", "size", "per_pos",
            "position", "depth",
        ];
        if !low.ends_with("_total") || not_a_count.iter().any(|w| low.contains(w)) {
            return None;
        }
        let tied = ["spec", "draft", "token", "mtp"]
            .iter()
            .any(|w| low.contains(w));
        if low.contains("accept") && tied {
            return Some("accepted");
        }
        low.contains("draft").then_some(if low.contains("token") {
            "drafted"
        } else {
            "rounds"
        })
    }

    /// With the MTP layer, one family of counters for each of rounds, drafted and right tokens, as
    /// tools that match names on `draft` and `accept` need; without it, not one line more than
    /// before.
    #[test]
    fn the_counters_of_the_drafts_are_one_family_each_and_only_with_the_layer() {
        let metrics = Metrics::default();
        let before = metrics.render("m");
        assert!(
            !before.contains("draft") && !before.contains("mtp"),
            "{before}"
        );
        let mut stats = rllm_runtime::model::DraftStats {
            sessions: 4,
            rounds: 10,
            drafted: 27,
            accepted: 15,
            accepted_at: [7, 5, 3],
            steps: 12,
            plain: 2,
            depths: [8, 10, 20, 10],
            caught_up: 33,
            no_room: 2,
            ..Default::default()
        };
        stats.faults[DraftStage::Round as usize] = 1;
        metrics.mtp_off.store(5, Relaxed);
        let mut graphs = rllm_runtime::model::GraphCounts::default();
        (graphs.commits.held, graphs.kept.bytes) = (6, 10 << 20);
        graphs.kept.most_bytes = 18 << 20;
        *metrics.drafts.lock().unwrap() = Some(DraftReport {
            stats,
            graphs,
            pages: [3, 9, 12, 40],
            ..DraftReport::default()
        });
        let text = metrics.render("m");
        assert!(text.starts_with(&before), "the lines before changed");
        let mut families: std::collections::BTreeMap<&str, Vec<String>> = Default::default();
        let mut sums: std::collections::BTreeMap<&str, u64> = Default::default();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let name = line.split(['{', ' ']).next().unwrap();
            let value: u64 = line.rsplit(' ').next().unwrap().parse().unwrap();
            if let Some(kind) = spec_kind(name) {
                let names = families.entry(kind).or_default();
                if !names.iter().any(|n| n == name) {
                    names.push(name.to_string());
                }
                *sums.entry(kind).or_default() += value;
            }
        }
        let one = |name: &str| vec![name.to_string()];
        assert_eq!(families["rounds"], one("rllm:draft_rounds_total"));
        assert_eq!(families["drafted"], one("rllm:draft_tokens_total"));
        assert_eq!(
            families["accepted"],
            one("rllm:draft_accepted_tokens_total")
        );
        assert_eq!(families.len(), 3, "{families:?}");
        assert_eq!(
            (sums["rounds"], sums["drafted"], sums["accepted"]),
            (10, 27, 15)
        );
        for line in [
            "rllm:draft_accepted_per_position_total{engine=\"0\",model_name=\"m\",position=\"2\"} 3",
            "rllm:mtp_faults_total{engine=\"0\",model_name=\"m\",stage=\"round\"} 1",
            "rllm:mtp_depth_total{engine=\"0\",model_name=\"m\",depth=\"2\"} 20",
            "rllm:mtp_catch_up_rows_total{engine=\"0\",model_name=\"m\"} 33",
            "rllm:mtp_kv_pages_total{engine=\"0\",model_name=\"m\"} 40",
            "rllm:mtp_sessions_no_room_total{engine=\"0\",model_name=\"m\"} 2",
            "rllm:mtp_requests_off_total{engine=\"0\",model_name=\"m\"} 5",
            "rllm:mtp_graphs{engine=\"0\",model_name=\"m\",kind=\"commit\"} 6",
            "rllm:mtp_graph_bytes{engine=\"0\",model_name=\"m\",kind=\"kept\"} 18874368",
            "rllm:mtp_graph_recording_seconds_total{engine=\"0\",model_name=\"m\",kind=\"plain\"} 0",
        ] {
            assert!(text.lines().any(|l| l == line), "{line} in\n{text}");
        }
    }

    /// What held the drafts back, rounds beside a read and what they waited, and the scales of the
    /// governor, each as the runtime has it. No name of them has a word that
    /// `tools/target/ref/spec_counts.py` takes for a counter of drafts.
    #[test]
    fn what_holds_the_drafts_back_is_shown_as_the_runtime_counts_it() {
        let metrics = Metrics::default();
        let stats = rllm_runtime::model::DraftStats {
            held: 11,
            held_all: 7,
            looks: 3,
            reading: 19,
            read_wait: Duration::from_millis(1250),
            ..Default::default()
        };
        let scales = rllm_runtime::governor::Scales {
            pace: 1.5,
            draft: 0.25,
            plain: 2.125,
            hold: 128,
            idle: 5,
            read_share: 0.03,
        };
        let stall = rllm_runtime::governor::Stall {
            episodes: 2,
            rounds: 40,
            most: 3_000,
            shares: 5,
            share: 1_024,
            most_share: 4_000,
            ..Default::default()
        };
        *metrics.drafts.lock().unwrap() = Some(DraftReport {
            stats,
            scales,
            stall,
            ..DraftReport::default()
        });
        let text = metrics.render("m");
        let names = [
            ("rllm:mtp_held_rounds_total", "counter", "11"),
            ("rllm:mtp_held_all_rounds_total", "counter", "7"),
            ("rllm:mtp_look_rounds_total", "counter", "3"),
            ("rllm:mtp_reading_rounds_total", "counter", "19"),
            ("rllm:mtp_read_wait_seconds_total", "counter", "1.25"),
            ("rllm:mtp_scale_pace", "gauge", "1.5"),
            ("rllm:mtp_scale_guess", "gauge", "0.25"),
            ("rllm:mtp_scale_plain", "gauge", "2.125"),
            ("rllm:mtp_stall_rounds", "gauge", "40"),
            ("rllm:mtp_stall_longest_rounds", "gauge", "3000"),
            ("rllm:mtp_stall_share", "gauge", "0.25"),
        ];
        // The episodes by their kind, in one family.
        let family = [
            "# TYPE rllm:mtp_stall_episodes_total counter",
            "rllm:mtp_stall_episodes_total{engine=\"0\",model_name=\"m\",kind=\"run\"} 2",
            "rllm:mtp_stall_episodes_total{engine=\"0\",model_name=\"m\",kind=\"share\"} 5",
        ];
        let lines: Vec<_> = text.lines().collect();
        assert!(
            lines.windows(3).any(|three| three == family),
            "{family:?} in\n{text}"
        );
        for (name, kind, value) in names {
            let lines = [
                format!("# TYPE {name} {kind}"),
                format!("{name}{{engine=\"0\",model_name=\"m\"}} {value}"),
            ];
            let at = text.lines().position(|l| l == lines[0]);
            let next = at.and_then(|at| text.lines().nth(at + 1));
            assert_eq!(next, Some(lines[1].as_str()), "{name} in\n{text}");
            let low = name.to_lowercase();
            assert!(
                !["spec", "draft", "accept"].iter().any(|w| low.contains(w)),
                "{name}"
            );
        }
    }
}
