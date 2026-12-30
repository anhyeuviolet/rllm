//! The front as the server sees it: a second card that reads the first `k` layers of a long prompt
//! ahead of the main card. The flags, the choice of cards, the start-up and what one prompt did
//! with the front. Every use of the front of the runtime is in this file, so that the runtime
//! changes this file only.
//!
//! The server comes to its second card in one of three modes ([`Mode`]): it picks the card itself,
//! which is the default; it takes the card that `--front-gpu` names; or it has none, with
//! `--single-gpu`.
//!
//! The runtime decides which prompt goes through the front and counts what each did
//! ([`FrontCounters`]); the server turns a front off for one request through
//! [`rllm_runtime::engine::Runner::open_request`].
use crate::metrics::FrontMetrics;
use cudarc::driver::CudaContext;
use rllm_cuda::{Card, CardMemory, pick_cards};
#[cfg(feature = "testing")]
use rllm_runtime::model::Poke;
use rllm_runtime::{
    engine::Runner,
    kv_format::KvFormat,
    model::{
        BandBudget, CONTEXT_BYTES, DEFAULT_POSITIONS, Fit, Front, FrontCounters, FrontOptions,
        FrontState, FrontTurn, HANG, KvOptions, Model, PREFILL_CHUNK, Progress, Revive, Session,
        check_band, limits_for,
    },
};
use rllm_text::sampler::{Random, Sampling};
use std::{
    fmt::Write,
    path::Path,
    time::{Duration, Instant},
};

/// `--front-layers`: the band holds layers `0..LAYERS`.
pub const LAYERS: usize = 10;
/// `--front-reserve-mib`: what the second card keeps for MTP and images.
pub const RESERVE_MIB: u64 = 2700;
/// `--front-timeout-ms`: the longest the engine thread waits for the front, while every other
/// request stands still.
pub const TIMEOUT: Duration = Duration::from_millis(1000);
/// How long the band may take to load, as `rllm-front` gives it.
const READY: Duration = Duration::from_secs(1800);

/// The flags of the cards and the front, as given.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Flags {
    /// The main card. None: card 0, as before these flags.
    pub gpu: Option<String>,
    /// The second card. None: the server picks one itself, unless `single_gpu`.
    pub front_gpu: Option<String>,
    /// `--single-gpu`: no second card. The server runs as without the flags of the front.
    pub single_gpu: bool,
    pub layers: Option<usize>,
    pub reserve_mib: Option<u64>,
    pub timeout_ms: Option<u64>,
    pub hang_ms: Option<u64>,
    /// `--front-test-fail`: the stage of start-up that fails, for tests.
    #[cfg(feature = "testing")]
    pub test_fail: Option<StartStage>,
}

/// How the server comes to its second card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// No flag names a second card: the server picks one, and reads on one card when none fits
    /// or its band fails at start-up.
    Auto,
    /// `--front-gpu`: that card, or no start.
    Named,
    /// `--single-gpu`.
    Off,
}

/// Where start-up with a second card failed, for the line `front failed:`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartStage {
    /// The band did not load.
    Load,
    /// It did not attach, or its warm-up failed.
    WarmUp,
}

impl StartStage {
    pub fn name(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::WarmUp => "warm-up",
        }
    }
    pub fn named(name: &str) -> Option<Self> {
        [Self::Load, Self::WarmUp]
            .into_iter()
            .find(|s| s.name() == name.trim())
    }
}

impl Flags {
    pub const USAGE: &str =
        "  --gpu UUID           the main card, as nvidia-smi names it. Default the first card
  --front-gpu UUID     the second card, which reads the first layers of long prompts ahead of the
                       main one. Without it the server picks the other card with the most memory
                       free that the band fits, and reads on the main card alone if none does
  --single-gpu         no second card: the main card alone, and no other card is looked at
  --front-layers K     layers of the second card, 2 to 39, default 10
  --front-reserve-mib N  memory of the second card left for other work, default 2700
  --front-timeout-ms N longest wait for the second card, default 1000. Past it the prompt is
                       read on the main card, and so is every later one until the card is back
  --front-hang-ms N    a second card busy so long while no prompt waits for it hangs. Default
                       10000, and never below --front-timeout-ms";
    /// Only in a build with the feature `testing`.
    #[cfg(feature = "testing")]
    pub const TEST_USAGE: &str =
        "  --front-test-fail load|warm-up  the band fails to load or to warm up at start-up";

    /// Takes `flag` if it is one of these. None: not one of them. Some(None): one of them with a
    /// value that is missing or no number.
    pub fn take(
        &mut self,
        flag: &str,
        value: impl FnOnce() -> Option<String>,
    ) -> Option<Option<()>> {
        let number = |text: Option<String>| text?.trim().parse::<u64>().ok();
        let taken = match flag {
            "--gpu" => value().map(|v| self.gpu = Some(v)),
            "--front-gpu" => value().map(|v| self.front_gpu = Some(v)),
            "--single-gpu" => {
                self.single_gpu = true;
                Some(())
            }
            "--front-layers" => number(value()).map(|k| self.layers = Some(k as usize)),
            "--front-reserve-mib" => number(value()).map(|n| self.reserve_mib = Some(n)),
            "--front-timeout-ms" => number(value())
                .filter(|&n| n > 0)
                .map(|n| self.timeout_ms = Some(n)),
            "--front-hang-ms" => number(value())
                .filter(|&n| n > 0)
                .map(|n| self.hang_ms = Some(n)),
            #[cfg(feature = "testing")]
            "--front-test-fail" => value()
                .and_then(|v| StartStage::named(&v))
                .map(|stage| self.test_fail = Some(stage)),
            _ => return None,
        };
        Some(taken)
    }

    pub fn mode(&self) -> Mode {
        if self.single_gpu {
            Mode::Off
        } else if self.front_gpu.is_some() {
            Mode::Named
        } else {
            Mode::Auto
        }
    }

    /// The layers of the band.
    pub fn k(&self) -> usize {
        self.layers.unwrap_or(LAYERS)
    }
    pub fn reserve_mib(&self) -> u64 {
        self.reserve_mib.unwrap_or(RESERVE_MIB)
    }
    pub fn timeout(&self) -> Duration {
        self.timeout_ms.map_or(TIMEOUT, Duration::from_millis)
    }
    /// `--front-hang-ms`, or [`HANG`] but never below the deadline.
    pub fn hang(&self) -> Duration {
        self.hang_ms
            .map_or(HANG.max(self.timeout()), Duration::from_millis)
    }

    /// What can be refused before any card is looked at, in one line.
    pub fn check(&self) -> Result<(), String> {
        let mut given = vec![
            ("--front-layers", self.layers.is_some()),
            ("--front-reserve-mib", self.reserve_mib.is_some()),
            ("--front-timeout-ms", self.timeout_ms.is_some()),
            ("--front-hang-ms", self.hang_ms.is_some()),
        ];
        #[cfg(feature = "testing")]
        given.push(("--front-test-fail", self.test_fail.is_some()));
        given.retain(|(_, given)| *given);
        if self.single_gpu {
            if self.front_gpu.is_some() {
                return Err(
                    "--single-gpu and --front-gpu: --single-gpu reads without a second card".into(),
                );
            }
            if let Some((flag, _)) = given.first() {
                return Err(format!(
                    "{flag} is for the second card, and there is none with --single-gpu"
                ));
            }
            return Ok(());
        }
        let k = self.k();
        check_band(k).map_err(|e| format!("--front-layers {k}: {e}"))?;
        if self.reserve_mib().checked_mul(1 << 20).is_none() {
            return Err("--front-reserve-mib is too large to fit in bytes".into());
        }
        let deadline = self.timeout();
        if self.hang() < deadline {
            return Err(format!(
                "--front-hang-ms {} is below the deadline of {} ms of --front-timeout-ms: a \
                 second card that is only slow would count as one that hangs",
                self.hang().as_millis(),
                deadline.as_millis()
            ));
        }
        if let (Some(main), Some(peer)) = (&self.gpu, &self.front_gpu)
            && main.trim().eq_ignore_ascii_case(peer.trim())
        {
            return Err(format!(
                "--gpu and --front-gpu both name {}: the second card has to be another one",
                peer.trim()
            ));
        }
        Ok(())
    }
}

/// The cards that the flags name.
#[derive(Debug, Clone)]
pub struct Cards {
    /// None: the primary context of card 0, as before these flags.
    pub main: Option<Card>,
    pub front: Option<Card>,
}

/// Finds the cards of `flags` in `seen`. Refuses a UUID that no card has, and one card in both
/// roles, also where `--gpu` is left out and the main card is card 0.
pub fn place(seen: &[Card], flags: &Flags) -> Result<Cards, String> {
    let names = || {
        if flags.single_gpu {
            return "Check the UUID and CUDA_VISIBLE_DEVICES.".into();
        }
        let all: Vec<String> = seen
            .iter()
            .map(|c| format!("{} ({})", c.uuid, c.name))
            .collect();
        format!("{} cards here: {}", seen.len(), all.join(", "))
    };
    let find = |flag: &str, uuid: &str| {
        let uuid = uuid.trim();
        let found = seen.iter().find(|c| c.uuid.eq_ignore_ascii_case(uuid));
        found
            .cloned()
            .ok_or_else(|| format!("{flag} {uuid}: no such card. {}", names()))
    };
    let main = flags.gpu.as_deref().map(|u| find("--gpu", u)).transpose()?;
    let Some(peer) = &flags.front_gpu else {
        return Ok(Cards { main, front: None });
    };
    let peer = find("--front-gpu", peer)?;
    let first = seen
        .first()
        .ok_or_else(|| "--front-gpu: this machine has no card".to_string())?;
    let main_uuid = main.as_ref().unwrap_or(first).uuid.clone();
    pick_cards(seen, &main_uuid, &peer.uuid).map_err(|e| {
        let flag = if flags.gpu.is_some() {
            "--gpu"
        } else {
            "card 0, the main card without --gpu,"
        };
        format!("{flag} and --front-gpu: {e}")
    })?;
    Ok(Cards {
        main,
        front: Some(peer),
    })
}

/// What the server picked for its second card, and the lines that say why.
#[derive(Debug, Clone)]
pub struct Selection {
    /// `live` when a card was chosen. Else why the server reads on one card: `absent`,
    /// `too_small` or `busy`.
    pub state: FrontState,
    pub chosen: Option<Card>,
    /// What the band is expected to take. None with no card besides the main one: then nothing
    /// was asked.
    pub budget: Option<BandBudget>,
    /// The line `front select:`, then its warnings.
    pub lines: Vec<String>,
}

/// What makes the band smaller, or its room larger.
const MORE_ROOM: &str = "a smaller --context, --kv-format fp4b, fewer --front-layers or a smaller \
                         --front-reserve-mib may make room";

/// Why a context past the default leaves the server without a second card. That is no error here, but
/// long prompts then read slower and images are refused, so the log says what was missing. `short`:
/// what the band lacks on the card that lacks least.
fn context_line(budget: &BandBudget, short: Option<(&Card, u64)>) -> Option<String> {
    let (card, short) = short.filter(|_| budget.positions > DEFAULT_POSITIONS)?;
    Some(format!(
        "front select: warning: the band for --context {} has no room on a second card: {} MiB are \
         missing on {}. The main card reads every prompt alone, and images need --vision-on-main; \
         {MORE_ROOM}",
        budget.positions,
        mib_up(short),
        card.uuid
    ))
}

/// What a card besides the main one was found to be.
enum Look {
    /// Its total less the reserve is below the band: it was not asked what is free.
    TooSmall,
    Asked(CardMemory, Fit),
    /// The driver did not say what is free on it.
    Unasked(String),
}

/// Picks the second card: of those that the band and the reserve fit now, the one with the most
/// memory free. `main` is the main card, one of `seen`, which this never moves. Every other card of
/// `seen` is a candidate. `memory` asks what is free on one: only for a card that the band and
/// `reserve_mib` fit by its total. `budget` is called once, and only when there is a candidate.
pub fn select(
    seen: &[Card],
    main: &Card,
    budget: impl FnOnce() -> Result<BandBudget, String>,
    reserve_mib: u64,
    mut memory: impl FnMut(&Card) -> Result<CardMemory, String>,
) -> Result<Selection, String> {
    let mut warnings = Vec::new();
    let largest = seen
        .iter()
        .filter(|c| c.total_bytes > main.total_bytes)
        .max_by(|a, b| {
            let more = a.total_bytes.cmp(&b.total_bytes);
            more.then(b.ordinal.cmp(&a.ordinal))
        });
    if let Some(largest) = largest {
        warnings.push(format!(
            "front select: warning: the main card {} is not the largest card seen ({})",
            main.uuid, largest.uuid
        ));
    }
    let mut others: Vec<&Card> = seen.iter().filter(|c| c.ordinal != main.ordinal).collect();
    others.sort_by_key(|c| c.ordinal);
    if others.is_empty() {
        let line = format!("front select: state=absent chosen=none main={}", main.uuid);
        return Ok(Selection {
            state: FrontState::Absent,
            chosen: None,
            budget: None,
            lines: [vec![line], warnings].concat(),
        });
    }
    let budget = budget()?;
    let reserve = reserve_mib << 20;
    let looks: Vec<Look> = others
        .iter()
        .map(|card| {
            if budget.check(card.total_bytes, reserve).is_err() {
                return Look::TooSmall;
            }
            match memory(card) {
                Ok(m) => {
                    let fit = budget.fit(card.total_bytes, m.free_bytes, reserve);
                    Look::Asked(m, fit)
                }
                Err(why) => Look::Unasked(why),
            }
        })
        .collect();
    // The most memory free, then the lower number.
    let chosen = others
        .iter()
        .zip(&looks)
        .filter_map(|(card, look)| match look {
            Look::Asked(m, Fit::Fits { .. }) => Some((*card, m.free_bytes)),
            _ => None,
        })
        .max_by(|a, b| a.1.cmp(&b.1).then(b.0.ordinal.cmp(&a.0.ordinal)))
        .map(|(card, _)| card);
    if chosen.is_none() {
        let room = |card: &Card| card.total_bytes.saturating_sub(reserve);
        let short = others.iter().zip(&looks).filter_map(|(card, look)| {
            let short = match look {
                Look::TooSmall | Look::Asked(_, Fit::TooSmall) => budget.total() - room(card),
                Look::Asked(_, Fit::Busy { short }) => *short,
                _ => return None,
            };
            Some((*card, short))
        });
        warnings.extend(context_line(&budget, short.min_by_key(|s| s.1)));
    }
    let small = |look: &Look| matches!(look, Look::TooSmall | Look::Asked(_, Fit::TooSmall));
    let state = if chosen.is_some() {
        FrontState::Live
    } else if looks.iter().all(small) {
        FrontState::TooSmall
    } else {
        FrontState::Busy
    };
    let mib = |bytes: u64| bytes >> 20;
    let mut line = format!(
        "front select: state={} chosen={} main={} reserve_mib={reserve_mib} need_mib={}",
        state.name(),
        chosen.map_or("none", |c| c.uuid.as_str()),
        main.uuid,
        mib_up(budget.total().saturating_add(reserve))
    );
    for (card, look) in others.iter().zip(&looks) {
        let _ = write!(
            line,
            " | card={} ordinal={} name=\"{}\" total_mib={}",
            card.uuid,
            card.ordinal,
            card.name,
            mib(card.total_bytes)
        );
        let why = match look {
            Look::TooSmall => "too_small",
            Look::Unasked(why) => {
                warnings.push(format!(
                    "front select: warning: the card {} did not say how much of it is free: {}",
                    card.uuid,
                    why.replace('\n', " ")
                ));
                "busy"
            }
            Look::Asked(m, fit) => {
                let others = card
                    .total_bytes
                    .saturating_sub(m.free_bytes + CONTEXT_BYTES);
                let spare = match *fit {
                    Fit::Fits { spare } => mib(spare) as i64,
                    Fit::Busy { short } => -(short.div_ceil(1 << 20) as i64),
                    Fit::TooSmall => 0,
                };
                let _ = write!(
                    line,
                    " free_mib={} others_mib={} spare_mib={spare}",
                    mib(m.free_bytes),
                    mib(others)
                );
                match fit {
                    Fit::Fits { .. } if chosen.is_some_and(|c| c.ordinal == card.ordinal) => {
                        "chosen"
                    }
                    Fit::Fits { .. } => "fits",
                    Fit::Busy { .. } => "busy",
                    Fit::TooSmall => "too_small",
                }
            }
        };
        let _ = write!(line, " why={why}");
    }
    Ok(Selection {
        state,
        chosen: chosen.cloned(),
        budget: Some(budget),
        lines: [vec![line], warnings].concat(),
    })
}

/// The line of a stage of start-up that failed in the mode that picks the card. The error is the
/// runtime's, and may name the budget: `server.sh` reads that word only at the start of a line
/// `front budget:`.
pub fn failed_line(stage: StartStage, error: &str) -> String {
    format!(
        "front failed: stage={} error={}",
        stage.name(),
        error.replace('\n', " ")
    )
}

/// What start-up decided of the cards before anything loads, and the lines that say so.
#[derive(Debug, Clone)]
pub struct Start {
    pub mode: Mode,
    pub cards: Cards,
    /// Why the server reads on one card, for good: `off`, `absent`, `too_small`, `busy` or
    /// `failed`. None while it has a band to load.
    pub state: Option<FrontState>,
    pub lines: Vec<String>,
}

/// The cards of `flags`, before the model or the band loads. `list` lists the cards: never called
/// with `--single-gpu` and no `--gpu`. `memory` asks a card what is free: only in the mode that
/// picks the card, and only for a card that the band and the reserve fit by its total. With
/// `--front-gpu` a band that would not leave the reserve free is refused here.
pub fn start(
    flags: &Flags,
    checkpoint: &Path,
    context: usize,
    format: &'static KvFormat,
    list: impl FnOnce() -> Result<Vec<Card>, String>,
    memory: impl FnMut(&Card) -> Result<CardMemory, String>,
) -> Result<Start, String> {
    let mode = flags.mode();
    let mut lines = Vec::new();
    let none = Cards {
        main: None,
        front: None,
    };
    let state = match mode {
        Mode::Off => {
            let cards = match &flags.gpu {
                Some(uuid) => {
                    let seen = list().map_err(|why| format!("--gpu {}: {why}", uuid.trim()))?;
                    place(&seen, flags)?
                }
                None => none,
            };
            lines.push("front select: state=off".into());
            return Ok(Start {
                mode,
                cards,
                state: Some(FrontState::Off),
                lines,
            });
        }
        Mode::Named => {
            let cards = place(&list()?, flags)?;
            let card = cards.front.as_ref().expect("named");
            let budget = budget(card, flags, checkpoint, context, format)?;
            lines.push(budget_line(card, flags, &budget));
            return Ok(Start {
                mode,
                cards,
                state: None,
                lines,
            });
        }
        Mode::Auto => {
            let seen = list()?;
            let cards = place(&seen, flags)?;
            let main = match &cards.main {
                Some(card) => card.clone(),
                None => seen.first().cloned().ok_or("this machine has no card")?,
            };
            let k = flags.k();
            let budget = || {
                let budget = Front::band_budget(checkpoint, k, context, format);
                budget.map_err(|e| format!("the band of layers 0..{k}: {e}"))
            };
            match select(&seen, &main, budget, flags.reserve_mib(), memory) {
                Err(why) => {
                    lines.push(failed_line(StartStage::Load, &why));
                    (cards, Some(FrontState::Failed))
                }
                Ok(selection) => {
                    lines.extend(selection.lines);
                    match selection.chosen {
                        Some(card) => {
                            let budget = selection.budget.expect("asked for a candidate");
                            lines.push(budget_line(&card, flags, &budget));
                            let cards = Cards {
                                front: Some(card),
                                ..cards
                            };
                            (cards, None)
                        }
                        None => (cards, Some(selection.state)),
                    }
                }
            }
        }
    };
    let (cards, state) = state;
    Ok(Start {
        mode,
        cards,
        state,
        lines,
    })
}

/// Opens the main model: on the primary context of card 0 as before, or on the card of `--gpu`.
pub fn open_main<'a>(
    cards: &Cards,
    checkpoint: &'a Path,
    manifest: &Path,
    sessions: usize,
    context: usize,
    kv: KvOptions,
) -> rllm_runtime::Result<Model<'a>> {
    let limits = limits_for(sessions, context);
    match &cards.main {
        None => Model::open_with_kv(checkpoint, manifest, true, limits, kv),
        Some(card) => {
            let ctx = CudaContext::new(card.ordinal)?;
            Model::open_on(ctx, checkpoint, manifest, true, limits, kv)
        }
    }
}

/// What the band of `flags` is expected to take of `card` at its peak, for one session of `context`
/// tokens in `format`, from the headers of the checkpoint alone. Refuses, before anything loads, a
/// band that would not leave `--front-reserve-mib` free.
pub fn budget(
    card: &Card,
    flags: &Flags,
    checkpoint: &Path,
    context: usize,
    format: &'static KvFormat,
) -> Result<BandBudget, String> {
    let k = flags.k();
    let refused = |e: rllm_runtime::RuntimeError| {
        format!(
            "--front-gpu {}: the band of layers 0..{k} does not fit {} with --front-reserve-mib \
             {}: {e}; {MORE_ROOM}",
            card.uuid,
            card.name,
            flags.reserve_mib()
        )
    };
    let budget = Front::band_budget(checkpoint, k, context, format).map_err(refused)?;
    budget
        .check(card.total_bytes, flags.reserve_mib() << 20)
        .map_err(refused)?;
    Ok(budget)
}

/// The line that says what the band is expected to take, before it loads. `server.sh` reads the
/// first number of MiB after "front budget" in it, so no other number comes before that one.
pub fn budget_line(card: &Card, flags: &Flags, budget: &BandBudget) -> String {
    format!(
        "front budget: the second card is expected to take {} MiB at its peak for the band of \
         layers 0..{}, of {} MiB less {} MiB reserved ({budget})",
        mib_up(budget.total()),
        flags.k(),
        card.total_bytes >> 20,
        flags.reserve_mib()
    )
}

/// Whole MiB, rounded up: a budget is never below what it stands for.
fn mib_up(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

/// How the band of `flags` opens on `card`: also how [`Model::tend_front`] opens it again.
pub fn band_options(
    card: &Card,
    flags: &Flags,
    context: usize,
    format: &'static KvFormat,
) -> FrontOptions {
    let mut options = FrontOptions::new(flags.k(), card.ordinal);
    options.positions = context;
    options.kv = KvOptions {
        pages: None,
        format,
        ..Default::default()
    };
    options.reserve_bytes = flags.reserve_mib() << 20;
    options.ready_within = READY;
    options
}

/// The error that `--front-test-fail` asks for at `stage`, if it does.
#[cfg(feature = "testing")]
pub fn made_to_fail(flags: &Flags, stage: StartStage) -> Option<String> {
    (flags.test_fail == Some(stage)).then(|| format!("--front-test-fail {}", stage.name()))
}

/// Loads the band on the second card, before the main model (as `rllm-front pipe` does): it is
/// the smaller load, and what fails there fails before the long one. Room for one session of the
/// whole context, whatever `--sessions` says: the band holds one prompt at a time. The runtime
/// checks the budget once more before it loads.
///
/// The deadline stays that of the runtime until [`attach`] has warmed the front up: the first
/// chunks on either card pay for what only they need, and must not count as a front that hangs.
pub fn open_band(
    card: &Card,
    flags: &Flags,
    checkpoint: &Path,
    manifest: &Path,
    context: usize,
    format: &'static KvFormat,
) -> Result<Front, String> {
    let k = flags.k();
    let failed = |e: &dyn std::fmt::Display| {
        format!(
            "the second card {}: the band of layers 0..{k} does not open on {}: {e}",
            card.uuid, card.name
        )
    };
    #[cfg(feature = "testing")]
    if let Some(why) = made_to_fail(flags, StartStage::Load) {
        return Err(failed(&why));
    }
    let options = band_options(card, flags, context, format);
    let front = Front::open_with(checkpoint.to_path_buf(), manifest.to_path_buf(), options);
    front.map_err(|e| failed(&e))
}

impl Start {
    /// Loads the band before the main model. If none was picked, keeps the reason from [`start`].
    pub fn before_main(
        &mut self,
        open: impl FnOnce(&Card) -> Result<Front, String>,
    ) -> Result<Option<Front>, String> {
        let Some(card) = &self.cards.front else {
            return Ok(None);
        };
        let band = loaded(self.mode, open(card))?;
        if band.is_none() {
            self.state = Some(FrontState::Failed);
        }
        Ok(band)
    }

    /// Warms the band up before prefixes are kept. Only a band that came up can come back.
    /// Otherwise the metrics say for good why the server reads on one card.
    pub fn after_main(
        &mut self,
        model: &mut Model<'_>,
        band: Option<Front>,
        flags: &Flags,
        metrics: &FrontMetrics,
        revive: impl FnOnce(&Card) -> Revive,
    ) -> Result<(), String> {
        if let (Some(band), Some(card)) = (band, &self.cards.front) {
            self.state = bring_up(model, band, &self.cards, flags, revive(card))?;
            if self.state.is_none() {
                metrics.chosen(&card.uuid, flags.k());
            }
        }
        if let Some(state) = self.state {
            metrics.set_start(state);
        }
        Ok(())
    }
}

/// A band of start-up that loaded, or None where it did not and the server reads on one card:
/// in the mode that picks the card that is one line `front failed:`; with `--front-gpu` the server
/// does not start.
pub fn loaded(mode: Mode, band: Result<Front, String>) -> Result<Option<Front>, String> {
    match band {
        Ok(front) => Ok(Some(front)),
        Err(why) if mode == Mode::Auto => {
            eprintln!("{}", failed_line(StartStage::Load, &why));
            Ok(None)
        }
        Err(why) => Err(why),
    }
}

/// Attaches the band of start-up and warms it up ([`attach`]), then has the model bring it back
/// with `revive` whenever it dies. When that fails: in the mode that picks the card, one line
/// `front failed:` and `failed`, for good; with `--front-gpu`, no start. None: the front is live.
pub fn bring_up(
    model: &mut Model<'_>,
    front: Front,
    cards: &Cards,
    flags: &Flags,
    revive: Revive,
) -> Result<Option<FrontState>, String> {
    match attach(model, front, cards, flags) {
        Ok(line) => {
            eprintln!("{line}");
            model.keep_front_alive(revive);
            Ok(None)
        }
        Err(why) if flags.mode() == Mode::Auto => {
            eprintln!("{}", failed_line(StartStage::WarmUp, &why));
            Ok(Some(FrontState::Failed))
        }
        Err(why) => Err(why),
    }
}

/// Attaches `front` to `model`, reads a made-up prompt of three chunks through it before the
/// server says it is ready, then sets the deadline of `--front-timeout-ms` and the hang of
/// `--front-hang-ms`. Returns the line for the log. What the warm-up read is in the counters of the
/// front: [`crate::served::Served`] counts from after it. A front that does not warm up is let go.
pub fn attach(
    model: &mut Model<'_>,
    front: Front,
    cards: &Cards,
    flags: &Flags,
) -> Result<String, String> {
    let peer = cards.front.as_ref().expect("a front has a card");
    let k = front.layers();
    // No client sent the warm-up: its longest wait is put back after it.
    let before = model.front_totals().unwrap_or_default();
    model.attach_front(front).map_err(|e| e.to_string())?;
    let warmed = warm_up(&mut &mut *model);
    #[cfg(feature = "testing")]
    let warmed = warmed.and_then(|()| match made_to_fail(flags, StartStage::WarmUp) {
        Some(why) => Err(why),
        None => Ok(()),
    });
    model.set_front_wait_longest(before.wait_longest);
    if let Err(e) = warmed {
        drop(model.detach_front());
        return Err(format!("the warm-up through the second card failed: {e}"));
    }
    let front = model.front_mut().expect("attached");
    front.set_timeout(flags.timeout());
    front.set_hang(flags.hang());
    let expected = match front.budget() {
        Some(budget) => format!("expected {} MiB at its peak", mib_up(budget.total())),
        None => "no budget".into(),
    };
    let taken = front.counters().band_peak_bytes >> 20;
    let main = match &cards.main {
        Some(card) => format!("{} ({})", card.uuid, card.name),
        None => "card 0".into(),
    };
    Ok(format!(
        "front: main card {main}, second card {} ({}, {} MiB) reads layers 0..{k}; {} MiB \
         reserved; band {expected}, {taken} MiB taken after the warm-up without the driver; \
         deadline {} ms",
        peer.uuid,
        peer.name,
        peer.total_bytes >> 20,
        flags.reserve_mib(),
        flags.timeout().as_millis()
    ))
}

/// Two chunks on one card, then three through the front. Neither session keeps prefixes.
pub(crate) struct WarmUp<S> {
    prompt: Vec<u32>,
    session: Option<S>,
    offset: usize,
    through: bool,
    random: Random,
}

impl<S> WarmUp<S> {
    pub fn new() -> Self {
        Self {
            prompt: (0..2 * PREFILL_CHUNK as u64 + 1)
                .map(|i| (1000 + i * i * 7919 % 100_000) as u32)
                .collect(),
            session: None,
            offset: 0,
            through: false,
            random: Random::new(0),
        }
    }

    pub fn close(&mut self, model: &mut impl Pipe<Session = S>) {
        if let Some(session) = self.session.take() {
            model.close(u64::MAX, session);
        }
    }

    /// Reads at most one chunk. True after the last one. A timeout ends the warm-up
    /// here, before the runtime could finish that prompt on one card.
    pub fn step(&mut self, model: &mut impl Pipe<Session = S>) -> Result<bool, String> {
        model.check_front()?;
        let tokens = if self.through {
            self.prompt.len()
        } else {
            PREFILL_CHUNK + 1
        };
        let prompt = &self.prompt[..tokens];
        if self.session.is_none() {
            self.session = Some(model.open_warm_up(tokens).map_err(|e| e.to_string())?);
        }
        let session = self.session.as_mut().expect("open");
        let progress = model
            .read(
                session,
                &prompt[self.offset..],
                &Sampling::default(),
                &mut self.random,
            )
            .map_err(|e| e.to_string())?;
        if matches!(progress, Progress::Read(0)) {
            return Err("the warm-up timed out".into());
        }
        let expected = if self.through {
            self.offset / PREFILL_CHUNK + 1
        } else {
            0
        };
        model.check_chunk(session, expected)?;
        if let Progress::Read(n) = progress {
            self.offset += n;
            return Ok(false);
        }
        self.close(model);
        model.sync_front()?;
        model.check_front()?;
        let done = self.through;
        self.through = true;
        self.random = Random::new(0);
        self.offset = 0;
        Ok(done)
    }
}

/// At start-up there is no other session to step in between.
fn warm_up(model: &mut impl Pipe) -> Result<(), String> {
    let mut warm = WarmUp::new();
    loop {
        match warm.step(model) {
            Ok(false) => continue,
            done => {
                warm.close(model);
                return done.map(|_| ());
            }
        }
    }
}

/// What the engine thread asks of a model about its front.
pub trait Pipe: Runner {
    /// A session without a prefix plan that can read through the front while it warms up.
    fn open_warm_up(&mut self, tokens: usize) -> rllm_runtime::Result<Self::Session>;
    /// What every front of the model did, the warm-ups included. None while none was attached.
    fn front_totals(&self) -> Option<FrontCounters>;
    /// What the front is doing. None while none was attached.
    fn front_state(&self) -> Option<FrontState>;
    fn tend_front(&mut self, now: Instant) -> FrontTurn;
    fn front_warmed(&mut self, now: Instant, warmed: Result<(), String>);
    fn between_prompts(&self) -> bool;
    fn set_front_wait_longest(&mut self, longest: Duration);
    fn check_front(&self) -> Result<(), String>;
    fn check_chunk(&self, session: &Self::Session, expected: usize) -> Result<(), String>;
    fn sync_front(&mut self) -> Result<(), String>;
    /// The fault of the next prompt through the front, if one is attached.
    #[cfg(feature = "testing")]
    fn poke(&mut self, poke: Option<Poke>);
    #[cfg(feature = "testing")]
    fn front_timeout(&self) -> Duration;
    #[cfg(feature = "testing")]
    fn fail_next_front_load(&mut self);
    /// Chunks of the prompt of `session` that went through the front so far.
    #[cfg(feature = "testing")]
    fn piped(&self, session: &Self::Session) -> usize;
}

impl Pipe for &mut Model<'_> {
    /// Its answer is no one's, so the MTP layer, if attached, does not follow it.
    fn open_warm_up(&mut self, tokens: usize) -> rllm_runtime::Result<Session> {
        Model::session_for(self, tokens, false)
    }
    fn front_totals(&self) -> Option<FrontCounters> {
        Model::front_totals(self)
    }
    fn front_state(&self) -> Option<FrontState> {
        Model::front_state(self)
    }
    fn tend_front(&mut self, now: Instant) -> FrontTurn {
        Model::tend_front(self, now)
    }
    fn front_warmed(&mut self, now: Instant, warmed: Result<(), String>) {
        Model::front_warmed(self, now, warmed);
    }
    fn between_prompts(&self) -> bool {
        Model::between_prompts(self)
    }
    fn set_front_wait_longest(&mut self, longest: Duration) {
        Model::set_front_wait_longest(self, longest);
    }
    fn check_front(&self) -> Result<(), String> {
        let front = self.front().ok_or("the front went")?;
        match front.error() {
            Some(why) => Err(why.to_string()),
            None => Ok(()),
        }
    }
    fn check_chunk(&self, session: &Session, expected: usize) -> Result<(), String> {
        self.check_front()?;
        let report = session.read_report();
        if report.piped != expected || report.fell_back {
            let why = self
                .front()
                .and_then(Front::last_refusal)
                .unwrap_or("no refusal");
            return Err(format!(
                "{} chunks went through the front, expected {expected}, fell back: {} ({why})",
                report.piped, report.fell_back
            ));
        }
        Ok(())
    }
    fn sync_front(&mut self) -> Result<(), String> {
        self.synchronize().map_err(|e| e.to_string())
    }
    #[cfg(feature = "testing")]
    fn poke(&mut self, poke: Option<Poke>) {
        if let Some(front) = Model::front_mut(self) {
            front.poke(poke);
        }
    }
    #[cfg(feature = "testing")]
    fn front_timeout(&self) -> Duration {
        self.front().map_or(TIMEOUT, Front::timeout)
    }
    #[cfg(feature = "testing")]
    fn fail_next_front_load(&mut self) {
        Model::fail_next_front_load(self);
    }
    #[cfg(feature = "testing")]
    fn piped(&self, session: &Session) -> usize {
        session.read_report().piped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(ordinal: usize, uuid: &str) -> Card {
        Card {
            ordinal,
            uuid: uuid.into(),
            name: format!("card {ordinal}"),
            total_bytes: 16 << 30,
        }
    }

    const A: &str = "GPU-aaaaaaaa-0000-0000-0000-000000000000";
    const B: &str = "GPU-bbbbbbbb-0000-0000-0000-000000000000";

    fn flags(line: &str) -> Option<Flags> {
        let mut flags = Flags::default();
        let mut words = line.split_whitespace().map(String::from);
        while let Some(flag) = words.next() {
            flags.take(&flag, || words.next())??;
        }
        Some(flags)
    }

    #[test]
    fn the_flags_of_the_front_have_their_defaults() {
        let none = flags("").unwrap();
        assert_eq!(none, Flags::default());
        assert_eq!(
            (none.k(), none.reserve_mib(), none.timeout()),
            (10, 2700, TIMEOUT)
        );
        assert!(none.check().is_ok());
        let all = flags(&format!(
            "--gpu {A} --front-gpu {B} --front-layers 8 --front-reserve-mib 3000 \
             --front-timeout-ms 250"
        ))
        .unwrap();
        assert_eq!(
            (all.gpu.as_deref(), all.front_gpu.as_deref()),
            (Some(A), Some(B))
        );
        assert_eq!(
            (all.k(), all.reserve_mib(), all.timeout()),
            (8, 3000, Duration::from_millis(250))
        );
        assert!(all.check().is_ok());
        for bad in [
            "--front-layers",
            "--front-layers ten",
            "--front-layers -1",
            "--front-reserve-mib x",
            "--front-timeout-ms 0",
            "--gpu",
        ] {
            assert!(flags(bad).is_none(), "{bad}");
        }
        let mut other = Flags::default();
        assert_eq!(other.take("--sessions", || Some("2".into())), None);
    }

    #[test]
    fn a_reserve_must_fit_in_bytes_in_both_modes() {
        for mode in ["".to_string(), format!("--front-gpu {B}")] {
            for mib in [1 << 44, u64::MAX] {
                let line = format!("{mode} --front-reserve-mib {mib}");
                assert!(
                    flags(&line)
                        .unwrap()
                        .check()
                        .unwrap_err()
                        .contains("--front-reserve-mib")
                );
            }
        }
    }

    #[test]
    fn what_cannot_work_is_refused_in_one_line() {
        let refused = |line: &str| flags(line).unwrap().check().unwrap_err();
        // These go without --front-gpu, and not with --single-gpu.
        for alone in [
            "--front-layers 8",
            "--front-reserve-mib 1",
            "--front-timeout-ms 5",
        ] {
            assert!(flags(alone).unwrap().check().is_ok(), "{alone}");
            let why = refused(&format!("--single-gpu {alone}"));
            let flag = alone.split(' ').next().unwrap();
            assert!(
                why.starts_with(flag) && why.contains("--single-gpu"),
                "{why}"
            );
        }
        for k in [0, 1, 40, 41] {
            let why = refused(&format!("--front-gpu {B} --front-layers {k}"));
            assert!(why.contains(&format!("--front-layers {k}: ")), "{why}");
            assert!(why.contains("2 <= k < 40"), "{why}");
        }
        for k in [2, 39] {
            assert!(
                flags(&format!("--front-gpu {B} --front-layers {k}"))
                    .unwrap()
                    .check()
                    .is_ok()
            );
        }
        let lower = A.to_lowercase().replace("gpu-", "GPU-");
        let why = refused(&format!("--gpu {A} --front-gpu {}", lower.to_lowercase()));
        assert!(why.contains("both name") && !why.contains('\n'), "{why}");
        // Only the main card: as before, on another card.
        assert!(flags(&format!("--gpu {A}")).unwrap().check().is_ok());
    }

    /// The flags of the second card without `--front-gpu` are those of the mode that picks it;
    /// `--single-gpu` takes none of them.
    #[test]
    fn the_flags_of_the_front_go_with_the_mode_that_picks_the_card() {
        let ok = |line: &str| {
            let flags = flags(line).unwrap_or_else(|| panic!("{line}: not taken"));
            flags.check().unwrap_or_else(|e| panic!("{line}: {e}"));
            flags
        };
        let picked = ok(
            "--front-layers 11 --front-reserve-mib 3000 --front-timeout-ms 400 \
                         --front-hang-ms 5000",
        );
        assert_eq!((picked.k(), picked.reserve_mib()), (11, 3000));
        assert_eq!(picked.hang(), Duration::from_millis(5000));
        assert!(!picked.single_gpu);
        assert_eq!(ok("").hang(), HANG);
        assert_eq!(ok(&format!("--gpu {A} --front-layers 8")).k(), 8);
        assert!(ok("--single-gpu").single_gpu);
        assert!(ok(&format!("--single-gpu --gpu {A}")).single_gpu);
        let refused = |line: &str| {
            let why = flags(line).unwrap().check().unwrap_err();
            assert!(!why.contains('\n'), "{why}");
            why
        };
        for line in [
            format!("--single-gpu --front-gpu {B}"),
            "--single-gpu --front-layers 8".into(),
            "--single-gpu --front-reserve-mib 1".into(),
            "--single-gpu --front-timeout-ms 5".into(),
            "--single-gpu --front-hang-ms 5000".into(),
        ] {
            let why = refused(&line);
            assert!(why.contains("--single-gpu"), "{line}: {why}");
        }
        for line in [
            "--front-hang-ms 999",
            "--front-timeout-ms 2000 --front-hang-ms 1999",
        ] {
            let why = refused(line);
            assert!(why.contains("--front-hang-ms"), "{line}: {why}");
        }
        assert_eq!(
            ok("--front-timeout-ms 2000 --front-hang-ms 2000")
                .hang()
                .as_millis(),
            2000
        );
        // Without --front-hang-ms the hang is never below the deadline.
        assert_eq!(ok("--front-timeout-ms 20000").hang().as_millis(), 20000);
        // The layers are checked in each mode that has a band.
        for line in [
            "--front-layers 1",
            &format!("--front-gpu {B} --front-layers 40"),
        ] {
            assert!(refused(line).contains("2 <= k < 40"), "{line}");
        }
        for bad in ["--front-hang-ms", "--front-hang-ms 0", "--front-hang-ms x"] {
            assert!(flags(bad).is_none(), "{bad}");
        }
    }

    /// `tools/target/server.sh` reads the MiB of this line.
    #[test]
    fn the_budget_line_says_its_mib_before_any_other_number() {
        let budget = BandBudget {
            weights: 10_010_851_330,
            regions: 11_410_604_032,
            workspace: 1_376_780_288,
            state: 17_448_960,
            kv: 566_231_040,
            kv_pages: 270,
            positions: 255_000,
            driver: 553_648_128,
        };
        let flags = flags(&format!("--front-gpu {B}")).unwrap();
        let line = budget_line(&card(1, B), &flags, &budget);
        let head = "front budget: the second card is expected to take 11950 MiB at its peak";
        assert!(line.starts_with(head), "{line}");
    }

    #[test]
    fn cards_are_found_by_their_uuid_and_never_twice() {
        let seen = [card(0, A), card(1, B)];
        let place = |line: &str| place(&seen, &flags(line).unwrap());
        let both = place(&format!("--gpu {B} --front-gpu {A}")).unwrap();
        assert_eq!(both.main.unwrap().ordinal, 1);
        assert_eq!(both.front.unwrap().ordinal, 0);
        // Without --gpu the main card stays the primary context of card 0.
        let peer = place(&format!("--front-gpu {}", B.to_lowercase())).unwrap();
        assert!(peer.main.is_none());
        assert_eq!(peer.front.unwrap().uuid, B);
        let none = place("").unwrap();
        assert!(none.main.is_none() && none.front.is_none());
        let missing = "GPU-cccccccc-0000-0000-0000-000000000000";
        for line in [format!("--gpu {missing}"), format!("--front-gpu {missing}")] {
            let why = place(&line).unwrap_err();
            assert!(
                why.contains("no such card") && why.contains(A) && why.contains(B),
                "{why}"
            );
        }
        // Card 0 is the main card when --gpu is left out.
        let why = place(&format!("--front-gpu {A}")).unwrap_err();
        assert!(why.contains("card 0") && why.contains("both"), "{why}");
    }

    const C: &str = "GPU-cccccccc-0000-0000-0000-000000000000";
    const D: &str = "GPU-dddddddd-0000-0000-0000-000000000000";
    const MIB: u64 = 1 << 20;

    /// A band as measured on the reference machine: 11,950 MiB at its peak. With 2,700 MiB reserved
    /// it needs 14,650 MiB: a card of 14,650 MiB and more is large enough, and one with 14,220.75
    /// MiB free and more fits (the context of 429.25 MiB counted once).
    fn band() -> BandBudget {
        BandBudget {
            weights: 10_010_851_330,
            regions: 11_410_604_032,
            workspace: 1_376_780_288,
            state: 17_448_960,
            kv: 566_231_040,
            kv_pages: 270,
            positions: 255_000,
            driver: 553_648_128,
        }
    }

    fn sized(ordinal: usize, uuid: &str, mib: u64) -> Card {
        Card {
            total_bytes: mib * MIB,
            ..card(ordinal, uuid)
        }
    }

    /// A machine whose cards have `free` MiB free, by ordinal; `None`: the driver fails to say.
    /// Returns the selection and the ordinals that were asked.
    fn pick(seen: &[Card], main: usize, free: &[(usize, Option<u64>)]) -> (Selection, Vec<usize>) {
        let mut asked = Vec::new();
        let memory = |card: &Card| {
            asked.push(card.ordinal);
            let (_, free) = free
                .iter()
                .find(|(o, _)| *o == card.ordinal)
                .expect("asked");
            let free = free.ok_or_else(|| "no context".to_string())?;
            Ok(CardMemory {
                ordinal: card.ordinal,
                total_bytes: card.total_bytes,
                free_bytes: free * MIB,
                took: Duration::from_millis(80),
            })
        };
        let selection = select(seen, &seen[main], || Ok(band()), 2700, memory).unwrap();
        (selection, asked)
    }

    /// Without a GPU: every way that [`select`] can end, and the line that says it.
    #[test]
    fn the_second_card_is_picked_by_what_is_free_and_never_the_main_one() {
        let head =
            format!("front select: state=live chosen={C} main={A} reserve_mib=2700 need_mib=14650");
        // Two that fit: the one with more free; the other is said to fit.
        let seen = [sized(0, A, 16384), sized(1, B, 16384), sized(2, C, 16384)];
        let (two, asked) = pick(&seen, 0, &[(1, Some(15000)), (2, Some(15500))]);
        assert_eq!(
            (two.state, two.chosen.as_ref().map(|c| c.ordinal)),
            (FrontState::Live, Some(2))
        );
        assert_eq!(asked, [1, 2]);
        assert_eq!(two.lines.len(), 1, "{:?}", two.lines);
        let line = &two.lines[0];
        assert!(
            line.starts_with(&format!("{head} | card={B} ordinal=1 ")),
            "{line}"
        );
        // free 15000, others 16384 - 15000 - 429.25 = 954.75, spare 15000 + 429.25 - 14650.
        let b = format!(
            "| card={B} ordinal=1 name=\"card 1\" total_mib=16384 free_mib=15000 others_mib=954 \
             spare_mib=779 why=fits"
        );
        let c = format!(
            "| card={C} ordinal=2 name=\"card 2\" total_mib=16384 free_mib=15500 others_mib=454 \
             spare_mib=1279 why=chosen"
        );
        assert!(line.contains(&b) && line.ends_with(&c), "{line}");
        assert_eq!(two.budget, Some(band()));
        // As much free on both: the lower number.
        let (tie, _) = pick(&seen, 0, &[(1, Some(15000)), (2, Some(15000))]);
        assert_eq!(tie.chosen.unwrap().ordinal, 1);
        // The main card is never a candidate, wherever it is.
        let (middle, asked) = pick(&seen, 1, &[(0, Some(15000)), (2, Some(14900))]);
        assert_eq!((middle.chosen.unwrap().ordinal, asked), (0, vec![0, 2]));
        assert!(middle.lines[0].contains(&format!("main={B} ")));

        // Too small by its total: never asked, and its block has nothing of what is free.
        let small = [sized(0, A, 16384), sized(1, B, 14649), sized(2, C, 12288)];
        let (too_small, asked) = pick(&small, 0, &[]);
        assert_eq!(
            (too_small.state, too_small.chosen.clone()),
            (FrontState::TooSmall, None)
        );
        assert!(asked.is_empty(), "{asked:?}");
        let line = &too_small.lines[0];
        assert!(
            line.starts_with("front select: state=too_small chosen=none "),
            "{line}"
        );
        assert!(line.ends_with(&format!(
            "| card={C} ordinal=2 name=\"card 2\" total_mib=12288 why=too_small"
        )));
        assert!(!line.contains("free_mib"), "{line}");
        // Exactly large enough.
        let edge = [sized(0, A, 16384), sized(1, B, 14650)];
        let (edge, asked) = pick(&edge, 0, &[(1, Some(14222))]);
        assert_eq!((edge.state, asked), (FrontState::Live, vec![1]));

        // A context past the default is why: one line more says what is missing, and where least.
        let long = || {
            Ok(BandBudget {
                positions: DEFAULT_POSITIONS + 1,
                ..band()
            })
        };
        let never = |_: &Card| -> Result<CardMemory, String> { panic!("asked") };
        let selection = select(&small, &small[0], long, 2700, never).unwrap();
        assert_eq!(selection.lines.len(), 2, "{:?}", selection.lines);
        assert_eq!(&selection.lines[0], line);
        let said = &selection.lines[1];
        assert!(said.contains("--context 262145 has no room"), "{said}");
        assert!(said.contains(&format!(": 1 MiB are missing on {B}.")));

        // Large enough but held by others: busy, the spare below 0 by what it lacks.
        let busy = [sized(0, A, 16384), sized(1, B, 12288), sized(2, C, 16384)];
        let (held, asked) = pick(&busy, 0, &[(2, Some(10000))]);
        assert_eq!((held.state, asked), (FrontState::Busy, vec![2]));
        let line = &held.lines[0];
        assert!(
            line.starts_with("front select: state=busy chosen=none "),
            "{line}"
        );
        // 10000 + 429.25 - 14650 = -4220.75: short by 4221.
        assert!(
            line.ends_with("free_mib=10000 others_mib=5954 spare_mib=-4221 why=busy"),
            "{line}"
        );
        // Just short of fitting is busy too.
        let (short, _) = pick(&busy, 0, &[(2, Some(14220))]);
        assert_eq!(short.state, FrontState::Busy);
        assert!(
            short.lines[0].ends_with("spare_mib=-1 why=busy"),
            "{}",
            short.lines[0]
        );
        // One that fits beside one that is busy and one that is too small.
        let mixed = [
            sized(0, A, 16384),
            sized(1, B, 16384),
            sized(2, C, 12288),
            sized(3, D, 16384),
        ];
        let (mixed, asked) = pick(&mixed, 0, &[(1, Some(9000)), (3, Some(15000))]);
        assert_eq!((mixed.chosen.unwrap().ordinal, asked), (3, vec![1, 3]));
        assert!(
            mixed.lines[0].contains("why=busy | card="),
            "{}",
            mixed.lines[0]
        );
        assert!(mixed.lines[0].contains("why=too_small | card="));

        // A card that does not say what is free cannot be used: busy, and a warning says why.
        let (unasked, _) = pick(&seen, 0, &[(1, None), (2, Some(15000))]);
        assert_eq!(unasked.chosen.unwrap().ordinal, 2);
        assert_eq!(unasked.lines.len(), 2);
        assert!(unasked.lines[0].contains(&format!(
            "| card={B} ordinal=1 name=\"card 1\" total_mib=16384 why=busy |"
        )));
        assert!(unasked.lines[1].starts_with(&format!(
            "front select: warning: the card {B} did not say how much of it is free: no context"
        )));
        let (none, _) = pick(&seen[..2], 0, &[(1, None)]);
        assert_eq!(none.state, FrontState::Busy);
    }

    #[test]
    fn a_main_card_alone_is_absent_and_asks_for_nothing() {
        let seen = [sized(0, A, 16384)];
        let memory = |_: &Card| -> Result<CardMemory, String> { panic!("asked a card") };
        let budget = || -> Result<BandBudget, String> { panic!("needed the budget") };
        let alone = select(&seen, &seen[0], budget, 2700, memory).unwrap();
        assert_eq!(
            (alone.state, alone.chosen, alone.budget),
            (FrontState::Absent, None, None)
        );
        assert_eq!(
            alone.lines,
            [format!("front select: state=absent chosen=none main={A}")]
        );
        // A budget that cannot be had is an error of the selection, once there is a candidate.
        let two = [sized(0, A, 16384), sized(1, B, 16384)];
        let memory = |_: &Card| -> Result<CardMemory, String> { panic!("asked a card") };
        let why = select(&two, &two[0], || Err("no headers".into()), 2700, memory).unwrap_err();
        assert_eq!(why, "no headers");
    }

    /// The main card stays, and a line says when it is not the largest.
    #[test]
    fn a_main_card_that_is_not_the_largest_is_said_and_kept() {
        let seen = [sized(0, A, 16384), sized(1, B, 24576), sized(2, C, 49152)];
        let (selection, _) = pick(&seen, 0, &[(1, Some(20000)), (2, Some(40000))]);
        assert_eq!(selection.chosen.unwrap().ordinal, 2);
        assert_eq!(
            selection.lines[1],
            format!("front select: warning: the main card {A} is not the largest card seen ({C})")
        );
        assert!(selection.lines[0].contains(&format!("main={A} ")));
        // The largest, or as large as the largest: no warning.
        for main in [2, 0] {
            let seen = [sized(0, A, 49152), sized(1, B, 24576), sized(2, C, 49152)];
            let (selection, _) = pick(&seen, main, &[(0, Some(1)), (1, Some(1)), (2, Some(1))]);
            assert_eq!(selection.lines.len(), 1, "{:?}", selection.lines);
        }
        // Also alone in its warning: absent, and larger cards cannot be seen.
        let seen = [sized(0, A, 16384)];
        let alone = select(
            &seen,
            &seen[0],
            || Ok(band()),
            2700,
            |_: &Card| unreachable!(),
        )
        .unwrap();
        assert_eq!(alone.lines.len(), 1);
    }

    /// `server.sh` takes the first number after these words: no line of the selection may have
    /// them.
    #[test]
    fn no_line_of_the_selection_has_the_words_of_the_budget_line() {
        let seen = [
            sized(0, A, 16384),
            sized(1, B, 49152),
            sized(2, C, 12288),
            sized(3, D, 16384),
        ];
        for free in [Some(10000), Some(30000), None] {
            let (selection, _) = pick(&seen, 0, &[(1, free), (3, Some(15000))]);
            for line in &selection.lines {
                for word in ["budget", "planned", "expect"] {
                    assert!(!line.contains(word), "{word}: {line}");
                }
                assert!(line.starts_with("front select: ") && !line.contains('\n'));
            }
        }
        let failed = failed_line(StartStage::WarmUp, "the band needs\nmore");
        assert_eq!(
            failed,
            "front failed: stage=warm-up error=the band needs more"
        );
    }

    #[test]
    fn single_gpu_names_the_requested_card_when_cuda_sees_none() {
        let flags = flags(&format!("--single-gpu --gpu {A}")).unwrap();
        for listed in [Err("CUDA_ERROR_NO_DEVICE".into()), Ok(Vec::new())] {
            let why = start(
                &flags,
                Path::new("no-such-checkpoint"),
                4096,
                rllm_runtime::kv_format::SERVICE,
                || listed,
                |_| panic!("asked a card"),
            )
            .unwrap_err();
            assert!(why.contains(&format!("--gpu {A}")), "{why}");
            assert!(!why.contains("0 cards here"), "{why}");
        }
    }

    /// What start-up looks at in each mode, before anything loads.
    #[test]
    fn start_up_looks_at_no_card_with_single_gpu_and_asks_only_in_the_mode_that_picks() {
        let none = Path::new("no-such-checkpoint");
        let fp8 = rllm_runtime::kv_format::SERVICE;
        let never = || -> Result<Vec<Card>, String> { panic!("listed the cards") };
        let no_memory = |_: &Card| -> Result<CardMemory, String> { panic!("asked a card") };
        // --single-gpu: one line, nothing listed, nothing asked.
        let off = start(
            &flags("--single-gpu").unwrap(),
            none,
            4096,
            fp8,
            never,
            no_memory,
        )
        .unwrap();
        assert_eq!((off.mode, off.state), (Mode::Off, Some(FrontState::Off)));
        assert_eq!(off.lines, ["front select: state=off"]);
        assert!(off.cards.main.is_none() && off.cards.front.is_none());
        // With --gpu the main card is found by its UUID, and no other card is named.
        let two = vec![sized(0, A, 16384), sized(1, B, 16384)];
        let listed = || Ok(two.clone());
        let off = start(
            &flags(&format!("--single-gpu --gpu {B}")).unwrap(),
            none,
            4096,
            fp8,
            listed,
            no_memory,
        )
        .unwrap();
        assert_eq!(off.cards.main.unwrap().ordinal, 1);
        assert!(off.cards.front.is_none());
        assert_eq!(off.lines, ["front select: state=off"]);
        assert!(!off.lines[0].contains(A));
        // The mode that picks, on a machine of one card: absent, and the checkpoint is not read.
        let one = || Ok(vec![sized(0, A, 16384)]);
        let alone = start(&Flags::default(), none, 4096, fp8, one, no_memory).unwrap();
        assert_eq!(
            (alone.mode, alone.state),
            (Mode::Auto, Some(FrontState::Absent))
        );
        assert_eq!(
            alone.lines,
            [format!("front select: state=absent chosen=none main={A}")]
        );
        assert!(
            alone.cards.main.is_none(),
            "the main card is still card 0 of before"
        );
        // Two cards and no headers of a band: start-up says it failed, and reads on one card.
        let listed = || Ok(two.clone());
        let failed = start(&Flags::default(), none, 4096, fp8, listed, no_memory).unwrap();
        assert_eq!(failed.state, Some(FrontState::Failed));
        assert_eq!(failed.lines.len(), 1);
        assert!(
            failed.lines[0].starts_with("front failed: stage=load error="),
            "{:?}",
            failed.lines
        );
        assert!(failed.cards.front.is_none());
        // A --gpu that names no card is refused in this mode as in the others.
        let listed = || Ok(two.clone());
        let why = start(
            &flags("--gpu GPU-x").unwrap(),
            none,
            4096,
            fp8,
            listed,
            no_memory,
        )
        .unwrap_err();
        assert!(why.contains("no such card"), "{why}");
        // --front-gpu: the card it names, without asking what is free.
        let listed = || Ok(two.clone());
        let named = start(
            &flags(&format!("--front-gpu {B}")).unwrap(),
            none,
            4096,
            fp8,
            listed,
            no_memory,
        );
        assert!(
            named
                .unwrap_err()
                .contains(&format!("--front-gpu {B}: the band"))
        );
    }
}
