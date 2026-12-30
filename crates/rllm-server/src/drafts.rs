//! The MTP layer as the server sees it: its flags, the memory it takes, and the start that refuses
//! a plan that does not fit rather than running out of memory while it serves. Without `--mtp`
//! nothing here loads, and the server is as before.
//!
//! The pages of the model are the same with and without the layer: the model takes them when it
//! opens, before the layer exists, as many as `--kv-pages` says or as the card has room for. The
//! layer has to fit beside them, and the plan below says whether it does, before it loads. Pages that
//! `--kv-pages` asked for are never fewer: such a plan is refused. Where nobody said how many, the
//! model gives back those that the layer needs, and the log says so:
//!
//! peak = what the card holds once the model is open + the layer (weights, the copy of the
//! `lm_head`, its pages, its buffers) + the recorded graphs that serving can make + the first
//! launches of kernels.
//!
//! Every cache of graphs is sized from what `--sessions` can make (rows of a step, and the regimes of
//! the attention kernels that contexts of `--context` tokens go through), and never beyond its cap.
//! Each says whether its bytes a graph were measured on the RTX 4060 Ti or are assumed. The graphs
//! of plain steps are there without the layer too: on the reference machine they are inside the
//! peak of today's server.
//!
//! What other programs held of the card when the server started is not this server's: a plan that
//! fits but for them may fit at the next try (exit code 12), one that does not fit alone never will
//! (10).
//!
//! The pages of the layer are those of one attention layer of the model for each of its pages, so
//! the layer has room for every session that the model takes.
use crate::exit::{Code, Failure};
use rllm_cuda::{CudaError, Others};
use rllm_runtime::{
    RuntimeError,
    governor::{Governor, READ_SHARE, SHARE_HIGH, SHARE_WINDOW, STALL, Scales, Stall, StallKind},
    model::{
        CONTEXT_BYTES, DraftReport, DraftStats, Graphs as Held, KEPT_GRAPHS, Model, MtpBytes,
        kv_tokens_of,
        mtp::{DraftHead, MTP_DEPTH, MTP_ROWS, Mtp},
    },
    step::MAX_ROWS,
};
use std::{
    fmt::Write,
    time::{Duration, Instant},
};

const MIB: f64 = (1 << 20) as f64;

/// Graphs of windows and of drafts that are kept by default, each, the oldest going for a new one.
pub const GRAPHS: usize = 16;
/// Graphs that the runtime keeps at most of plain steps, and of commits.
const STEP_CAP: usize = 48;
const COMMIT_CAP: usize = MAX_ROWS;
/// Bytes of one recorded graph, as the driver gave them on the RTX 4060 Ti: 22 graphs of windows
/// took 190 MiB and 48 of drafts 58 MiB (`gpu_graphs_of_four_sessions_at_mixed_depths`), a plain
/// step about 9 MB with its rows kept or not (`gpu_time_plain_steps_with_the_layer_behind`). A
/// commit is taken for 2 MiB, less than what was left of the 296 MiB of that run. A graph that
/// goes gives the driver nothing back, but the next ones take that memory again: what counts is the
/// most held at once.
const WINDOW_GRAPH: u64 = 9 << 20;
const DRAFT_GRAPH: u64 = 3 << 19;
const STEP_GRAPH: u64 = 9 << 20;
const COMMIT_GRAPH: u64 = 2 << 20;
/// What the driver takes for the first launches of the kernels of the layer (a guess).
const FIRST_LAUNCHES: u64 = 64 << 20;
/// Positions up to which a row needs no scores beyond the budget of the index, and the fewest
/// groups that the scores of a row have room for beyond it (`Regime` of the runtime).
const BUDGET: usize = 2_048;
const SCALAR_GROUPS: usize = 1_024;
/// The largest `--card-ceiling-mib` whose bytes a `u64` holds.
const MOST_MIB: u64 = u64::MAX >> 20;

/// The flags of the MTP layer, as given.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Flags {
    pub on: bool,
    pub depth: Option<usize>,
    pub head: Option<DraftHead>,
    pub graphs: Option<usize>,
    pub min_capacity: Option<usize>,
    pub ceiling_mib: Option<u64>,
    pub read_share: Option<f32>,
}

impl Flags {
    pub const USAGE: &str = "  --mtp                draft up to three tokens a step with the MTP layer of the checkpoint.
                       Off by default. Answers are the same with it, bit for bit
  --mtp-depth N        tokens a round drafts at most, 0 to 3, default 3
  --draft-head NAME    what drafts read in place of the lm_head: 2bit (default), fp8 or bf16
  --mtp-graphs N       recorded graphs of windows and of drafts kept, each, default 16
  --min-capacity N     tokens that the KV pages must hold at least with --mtp. Default none: without
                       --kv-pages too, the server starts with the pages that fit, if they hold one
                       request of --context
  --card-ceiling-mib N the most the main card may hold at its peak with --mtp, default all of it
  --mtp-read-share F   while a prompt is read, the share of a plain step and that reading that drafts
                       beside it may add, 0 or more, default 0.03: the reading slows by as much";

    /// As [`crate::front::Flags::take`].
    pub fn take(
        &mut self,
        flag: &str,
        value: impl FnOnce() -> Option<String>,
    ) -> Option<Option<()>> {
        let number = |text: Option<String>| text?.trim().parse::<u64>().ok();
        let taken = match flag {
            "--mtp" => {
                self.on = true;
                Some(())
            }
            "--mtp-depth" => number(value())
                .filter(|&n| n <= MTP_DEPTH as u64)
                .map(|n| self.depth = Some(n as usize)),
            "--draft-head" => value()
                .and_then(|v| v.parse().ok())
                .map(|h| self.head = Some(h)),
            "--mtp-graphs" => number(value())
                .filter(|&n| n > 0)
                .map(|n| self.graphs = Some(n as usize)),
            "--min-capacity" => number(value())
                .filter(|&n| n > 0)
                .and_then(|n| usize::try_from(n).ok())
                .map(|n| self.min_capacity = Some(n)),
            "--card-ceiling-mib" => number(value())
                .filter(|&n| (1..=MOST_MIB).contains(&n))
                .map(|n| self.ceiling_mib = Some(n)),
            "--mtp-read-share" => value()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|share| share.is_finite() && *share >= 0.)
                // -0 is 0, and the log says so.
                .map(|share| self.read_share = Some(share.abs())),
            _ => return None,
        };
        Some(taken)
    }

    /// The other flags mean nothing without `--mtp`.
    pub fn check(&self) -> Result<(), String> {
        let others = [
            self.depth.is_some(),
            self.head.is_some(),
            self.graphs.is_some(),
            self.min_capacity.is_some(),
            self.ceiling_mib.is_some(),
            self.read_share.is_some(),
        ];
        if !self.on && others.into_iter().any(|given| given) {
            return Err("--mtp-depth, --draft-head, --mtp-graphs, --min-capacity, \
                        --card-ceiling-mib and --mtp-read-share need --mtp"
                .into());
        }
        Ok(())
    }

    /// What the flags alone refuse, before anything loads: a floor that `sessions` sessions of
    /// `context` tokens never need, a ceiling below `weights`, the bytes of the weights of the
    /// model and of the layer in the headers of the checkpoint, and one below those with the graphs
    /// and the first launches that the plan counts whatever the pages. All the same at every try.
    pub fn check_before_loading(
        &self,
        sessions: usize,
        context: usize,
        weights: Option<u64>,
    ) -> Result<(), Failure> {
        let most = sessions.saturating_mul(context);
        if let Some(floor) = self.min_capacity.filter(|&floor| floor > most) {
            return Err(Failure::new(
                Code::Config,
                format!(
                    "--mtp: --min-capacity {floor} is more than the {most} tokens of --sessions \
                     {sessions} and --context {context}"
                ),
            ));
        }
        if let (Some(mib), Some(weights)) = (self.ceiling_mib, weights)
            && mib << 20 < weights
        {
            return Err(Failure::new(
                Code::Config,
                format!(
                    "--mtp: --card-ceiling-mib {mib} is below the {:.0} MiB of the weights of the \
                     model and its MTP layer",
                    weights as f64 / MIB
                ),
            ));
        }
        // What this server holds at its peak with no page at all: the plan says the same once the
        // model has loaded, with more.
        let graphs = graph_caches(sessions, context, self.graphs());
        let fixed = weights.map(|w| w + graphs.iter().map(Graphs::total).sum::<u64>());
        if let (Some(mib), Some(least)) = (self.ceiling_mib, fixed.map(|f| f + FIRST_LAUNCHES))
            && mib << 20 < least
        {
            return Err(Failure::new(
                Code::Config,
                format!(
                    "--mtp: this server would hold at least {:.0} MiB of the main card at its \
                     peak, more than its {mib} MiB: the weights of the model and its MTP layer, \
                     the graphs and the first launches, before any page, so no --kv-pages fits",
                    least as f64 / MIB
                ),
            ));
        }
        Ok(())
    }

    pub fn depth(&self) -> usize {
        self.depth.unwrap_or(MTP_DEPTH)
    }
    /// The 2-bit copy, which picks one row in 64 and lets the exact rows decide.
    pub fn head(&self) -> DraftHead {
        self.head.unwrap_or(DraftHead::TwoBit)
    }
    pub fn graphs(&self) -> usize {
        self.graphs.unwrap_or(GRAPHS)
    }
    /// As [`Governor::set_read_share`].
    pub fn read_share(&self) -> f32 {
        self.read_share.unwrap_or(READ_SHARE)
    }
}

/// What the plan is made for, beside the flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Serving {
    pub sessions: usize,
    pub context: usize,
    /// Whether the pages came from `--kv-pages`: then too few tokens is a wrong flag.
    pub pages_given: bool,
    /// What other programs held of the main card when the server started, before it made its
    /// context there.
    pub others: u64,
}

/// What the plan takes for what other programs hold of the main card, from what
/// [`rllm_cuda::held_by_others`] found, and what `say` is told where that is not known.
///
/// Where the context of this server was not told apart (the card gave no second context, as it
/// gives none in exclusive-process mode), what is held has that context in it. It is then taken
/// for [`CONTEXT_BYTES`], the most that one context was measured to take on these cards (429 MiB on
/// the second card of the reference machine, 106 on the RTX 4060 Ti): so a plan that is over its
/// ceiling by itself, by its own numbers with a context that large, is refused with code 10 and not
/// with the 12 on which a supervisor tries again, and again. One that is over by less than what the
/// context really takes less that is refused with 10 too, though what others hold decides it. Where
/// nothing is known, all of what the card holds counts as this server's.
pub fn others_held(found: Result<Others, CudaError>, mut say: impl FnMut(String)) -> u64 {
    let mib = |bytes: u64| bytes as f64 / MIB;
    match found {
        Ok(Others {
            bytes,
            context_bytes: Some(_),
            ..
        }) => bytes,
        Ok(Others { bytes, .. }) => {
            let others = bytes.saturating_sub(CONTEXT_BYTES);
            say(format!(
                "--mtp: what other programs hold of the main card is not known apart from the \
                 context of this server (the card gave no second context, or it held one \
                 already): of the {:.0} MiB held, {:.0} count as theirs, less a context of {:.0} \
                 MiB",
                mib(bytes),
                mib(others),
                mib(CONTEXT_BYTES)
            ));
            others
        }
        Err(e) => {
            say(format!(
                "--mtp: what other programs hold of the main card is not known ({e}): all of what \
                 it holds counts as this server's"
            ));
            0
        }
    }
}

/// The regimes of the attention kernels that rows of contexts of up to `context` tokens can need:
/// one below the budget of the index, and one for every power of two of groups beyond it, up to
/// those of the longest context. Sessions of other lengths side by side mix the flags of these, so
/// it is a guess at what occurs, not a bound.
pub fn regimes(context: usize) -> usize {
    if context <= BUDGET {
        return 1;
    }
    let most = (context / 4).next_power_of_two().max(SCALAR_GROUPS);
    1 + (most / SCALAR_GROUPS).trailing_zeros() as usize + 1
}

/// One cache of recorded graphs in the plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Graphs {
    pub name: &'static str,
    /// Graphs that it holds at most: the shapes that serving can make, or its cap if fewer.
    pub most: usize,
    pub bytes: u64,
    /// Whether the bytes of a graph were measured, on the RTX 4060 Ti, or are assumed.
    pub measured: bool,
    /// Whether it is there without the layer as well.
    pub without_layer: bool,
}

impl Graphs {
    pub fn total(&self) -> u64 {
        self.most as u64 * self.bytes
    }
}

/// The caches of `sessions` sessions of up to `context` tokens, with `graphs` graphs of windows and
/// of drafts kept each.
pub fn graph_caches(sessions: usize, context: usize, graphs: usize) -> Vec<Graphs> {
    let regimes = regimes(context);
    // A plain step has a row for every session in it. A window up to four for each; so many rows
    // have a commit each. A draft of one session reads 1 to 4 rows and drafts 1 to 3; one of more
    // sessions reads one row each and drafts as deep as the deepest, all in the one regime of the
    // longest context; and rows that are read without a draft need no regime.
    let steps = sessions.min(MAX_ROWS) * regimes;
    let windows = (MTP_ROWS * sessions).min(MAX_ROWS) * regimes;
    let drafts = MTP_ROWS * MTP_DEPTH + sessions.saturating_sub(1) * MTP_DEPTH + MAX_ROWS;
    let of = |name, shapes: usize, cap: usize, bytes, measured, without_layer| Graphs {
        name,
        most: shapes.min(cap),
        bytes,
        measured,
        without_layer,
    };
    vec![
        of("plain steps", steps, STEP_CAP, STEP_GRAPH, true, true),
        of("kept steps", steps, KEPT_GRAPHS, STEP_GRAPH, true, false),
        of("windows", windows, graphs, WINDOW_GRAPH, true, false),
        of(
            "commits",
            (MTP_ROWS * sessions).min(MAX_ROWS),
            COMMIT_CAP,
            COMMIT_GRAPH,
            false,
            false,
        ),
        of("drafts", drafts, graphs, DRAFT_GRAPH, true, false),
    ]
}

/// Pages that one request of `context` tokens needs in the pool of the model, which the start
/// checks first (`Model::room`): every array of the KV rounds its bytes up to whole pages of
/// `page_bytes` by itself, as `KvLayout::pages` counts. `blocks` are the bytes of `PREFILL_CHUNK`
/// tokens in each array (`Model::kv_blocks`), the only thing of the layout that the model tells.
/// Exact for an array of one-token units. An array of units of several tokens (the compressed keys
/// of the indexer) is counted by the bytes of the units that its tokens fill in part: that is
/// under by less than one unit, and so by a page at most, only where that falls on the edge of a
/// page. Never over.
pub fn pages_for_context(blocks: &[usize], context: usize, page_bytes: usize) -> usize {
    let chunk = rllm_runtime::model::PREFILL_CHUNK as u128;
    let page = (page_bytes as u128).max(1);
    let pages: u128 = blocks
        .iter()
        .map(|&block| {
            (context as u128 * block as u128)
                .div_ceil(chunk)
                .div_ceil(page)
        })
        .sum();
    usize::try_from(pages).unwrap_or(usize::MAX)
}

/// What the card would hold with the layer, and whether that is enough and fits.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Memory of the main card, and the most it may hold.
    pub card: u64,
    pub ceiling: u64,
    /// What the card holds once the model is open, before the layer: this and any other program.
    /// In the plan as loaded, with what the layer took.
    pub used: u64,
    /// Pages of the layer that `used` holds: none before the layer loads, all of them after.
    pub loaded_pages: usize,
    /// What other programs held of it when the server started.
    pub others: u64,
    /// Pages of the model and the tokens they hold, and the tokens of `--min-capacity`, if given.
    pub kv_pages: usize,
    pub kv_tokens: usize,
    pub min_capacity: Option<usize>,
    /// Bytes of [`rllm_runtime::model::PREFILL_CHUNK`] tokens in all KV arrays of the model, which
    /// the tokens of a number of pages come from.
    pub block: usize,
    /// The `--context` of the server, and the pages that one request of so many tokens needs: the
    /// start refuses fewer, so no page count below it is ever suggested. 0 where not known.
    pub context: usize,
    pub context_pages: usize,
    /// The weights, the copy of the `lm_head`, pages and buffers of the layer.
    pub mtp: MtpBytes,
    pub graphs: Vec<Graphs>,
    pub first_launches: u64,
    pub pages_given: bool,
}

/// What [`Plan::pages_that_fit`] finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pages {
    /// So many pages fit, with so many tokens, at least `--min-capacity`.
    Fit(usize, usize),
    /// None fits with the tokens of a `--min-capacity` that was given.
    Floor,
    /// Pages that fit hold less than one request of `--context` tokens, which the start refuses
    /// before it looks at the plan: no `--kv-pages` is of use for this `--context`.
    Context,
    /// Not even one page fits.
    None,
}

impl Plan {
    /// `weights`: None for those of the checkpoint, as its headers say. A made-up layer of a test
    /// says its own.
    pub fn new(
        model: &Model<'_>,
        flags: &Flags,
        serving: Serving,
        weights: Option<usize>,
    ) -> Result<Self, Failure> {
        let fail = |e: RuntimeError| Failure::new(Code::of(&e), format!("--mtp: {e}"));
        let mut mtp = model
            .mtp_bytes(serving.sessions, flags.head(), weights.is_none())
            .map_err(fail)?;
        if let Some(weights) = weights {
            mtp.weights = weights;
        }
        let card = model.card_bytes().map_err(fail)? as u64;
        let free = model.free_bytes().map_err(fail)? as u64;
        let pages = model.kv_pages()[3];
        let blocks = model.kv_blocks();
        let block = blocks.iter().sum();
        let context_pages = pages_for_context(&blocks, serving.context, mtp.page_bytes);
        Ok(Self {
            context_pages,
            ..Self::of([card, free], [pages, block], mtp, flags, serving)
        })
    }

    /// The plan of a card of `card` bytes with `free` of them free once the model is open, with
    /// `pages` pages of the model whose `PREFILL_CHUNK` tokens take `block` bytes, and `mtp`, as
    /// [`Model::mtp_bytes`] gives it for those pages.
    pub fn of(
        [card, free]: [u64; 2],
        [pages, block]: [usize; 2],
        mtp: MtpBytes,
        flags: &Flags,
        serving: Serving,
    ) -> Self {
        let ceiling = flags.ceiling_mib.and_then(|mib| mib.checked_mul(1 << 20));
        let used = card - free.min(card);
        Self {
            card,
            ceiling: ceiling.map_or(card, |bytes| bytes.min(card)),
            used,
            loaded_pages: 0,
            others: serving.others.min(used),
            kv_pages: pages,
            kv_tokens: kv_tokens_of(pages, block),
            min_capacity: flags.min_capacity,
            block,
            context: serving.context,
            context_pages: 0,
            mtp,
            graphs: graph_caches(serving.sessions, serving.context, flags.graphs()),
            first_launches: FIRST_LAUNCHES,
            pages_given: serving.pages_given,
        }
    }

    /// The plan once the layer has loaded and taken `took` bytes of the card, of which `buffers`
    /// of its buffers: what it took is in `used`, its pages with it, and what is left of it is
    /// what it has yet to take.
    pub fn as_loaded(&self, took: u64, buffers: usize) -> Self {
        Self {
            used: self.used + took,
            loaded_pages: self.loaded_pages + self.mtp.pages,
            mtp: MtpBytes {
                weights: 0,
                head: 0,
                pages: 0,
                buffers: self.mtp.buffers - buffers.min(self.mtp.buffers),
                ..self.mtp
            },
            ..self.clone()
        }
    }

    /// What the log says when the model has given back all but `pages` of its pages.
    fn fewer_pages(&self, pages: usize) -> String {
        format!(
            "MTP plan: the model gives back {} of its {} KV pages to make room for the layer, as no \
             --kv-pages asked for them; the {pages} left hold {} tokens; other programs held {:.0} \
             MiB of the card at the start",
            self.kv_pages - pages,
            self.kv_pages,
            self.tokens_of(pages),
            self.others as f64 / MIB
        )
    }

    /// The plan as loaded once the model has given back all but `pages` of its pages.
    fn after_shrink(&self, pages: usize) -> Self {
        Self {
            used: self.used - ((self.kv_pages - pages) * self.mtp.page_bytes) as u64,
            kv_pages: pages,
            kv_tokens: self.tokens_of(pages),
            ..self.clone()
        }
    }

    /// What the layer adds to the card while it serves, all of it: what a server without the layer
    /// would also hold is left out.
    pub fn added(&self) -> u64 {
        let graphs = self.graphs.iter().filter(|g| !g.without_layer);
        self.mtp.total() as u64 + graphs.map(Graphs::total).sum::<u64>() + self.first_launches
    }

    /// The most the card holds while it serves, with what other programs hold.
    pub fn peak(&self) -> u64 {
        let without = self.graphs.iter().filter(|g| g.without_layer);
        self.used + self.added() + without.map(Graphs::total).sum::<u64>()
    }

    /// The same of this server alone.
    pub fn own_peak(&self) -> u64 {
        self.peak().saturating_sub(self.others)
    }

    /// Tokens that `pages` pages of the model hold, as [`Model::kv_tokens`] counts them.
    pub fn tokens_of(&self, pages: usize) -> usize {
        kv_tokens_of(pages, self.block)
    }

    /// The plan as `--kv-pages pages` would make it, as [`Plan::of`] would at the start: so many
    /// pages of the model, which `used` holds, and their share of pages of the layer, which the
    /// layer adds, or which `used` holds too once it has loaded.
    pub fn with_pages(&self, pages: usize) -> Self {
        let page = self.mtp.page_bytes as u64;
        let layer = MtpBytes::pages_for(pages, self.mtp.layers);
        let (mut now, mut then) = (self.kv_pages, pages);
        let (mut loaded, mut planned) = (0, layer);
        if self.loaded_pages > 0 {
            (now, then) = (now + self.loaded_pages, then + layer);
            (loaded, planned) = (layer, 0);
        }
        let used = (self.used + then as u64 * page).saturating_sub(now as u64 * page);
        Self {
            used,
            loaded_pages: loaded,
            kv_pages: pages,
            kv_tokens: self.tokens_of(pages),
            mtp: MtpBytes {
                pages: planned,
                ..self.mtp
            },
            pages_given: true,
            ..self.clone()
        }
    }

    /// The most pages of the model, at most those of now, with which the card stays under the
    /// ceiling beside what other programs hold: a driver may hold a few MiB for good, and a start
    /// with pages that do not leave them out would be refused again. Where none fits so, those with
    /// which this server alone does. And whether they hold the tokens of `--min-capacity`, if it was
    /// given. Never fewer than one request of `--context` tokens needs: the start refuses those
    /// before the plan is looked at, so a refusal that named them would be refused again in other
    /// words.
    pub fn pages_that_fit(&self) -> Pages {
        match self.most_pages(Self::peak) {
            Pages::Fit(pages, tokens) => Pages::Fit(pages, tokens),
            _ => self.most_pages(Self::own_peak),
        }
    }

    /// As [`Plan::pages_that_fit`], by one of the peaks.
    fn most_pages(&self, peak: impl Fn(&Self) -> u64) -> Pages {
        let fits = |pages: usize| peak(&self.with_pages(pages)) <= self.ceiling;
        let least = self.context_pages.max(1);
        let Some(most) = (least..=self.kv_pages).rev().find(|&pages| fits(pages)) else {
            return match least > 1 {
                true => Pages::Context,
                false => Pages::None,
            };
        };
        match self.tokens_of(most) {
            tokens if self.min_capacity.is_none_or(|floor| tokens >= floor) => {
                Pages::Fit(most, tokens)
            }
            _ => Pages::Floor,
        }
    }

    /// How many pages the model has to go on with where nobody said how many (`--kv-pages`) and the
    /// card would hold more than the ceiling at its peak: the most that stay under it, with what
    /// other programs hold, as the default number of pages goes by what is free. None where nothing
    /// has to change, and where the pages that fit hold less than one request of `--context` tokens
    /// or those of `--min-capacity`: [`Plan::check`] then refuses the plan as it is.
    pub fn pages_to_keep(&self) -> Option<usize> {
        if self.pages_given || self.peak() <= self.ceiling {
            return None;
        }
        // The pages that the layer has loaded stay: only those of the model can go then.
        let peak = |pages: usize| match self.loaded_pages {
            0 => self.with_pages(pages).peak(),
            _ => self.peak() - ((self.kv_pages - pages) * self.mtp.page_bytes) as u64,
        };
        (self.context_pages.max(1)..self.kv_pages)
            .rev()
            .find(|&pages| peak(pages) <= self.ceiling)
            .filter(|&pages| {
                self.min_capacity
                    .is_none_or(|floor| self.tokens_of(pages) >= floor)
            })
    }

    /// Whether the model could give back pages enough if other programs held nothing of the card,
    /// where it cannot now: the next try may go through as it is.
    fn others_in_the_way(&self) -> bool {
        let alone = Self {
            used: self.used - self.others,
            others: 0,
            ..self.clone()
        };
        self.others > 0 && self.pages_to_keep().is_none() && alone.pages_to_keep().is_some()
    }

    /// The most tokens that pages of the model can hold with this plan on a card that holds nothing
    /// else, under the ceiling.
    pub fn most_tokens(&self) -> usize {
        let page = self.mtp.page_bytes as u64 * (self.mtp.layers.max(1) as u64 + 1);
        let room = self.ceiling.saturating_sub(self.own_peak());
        // A page of the layer for every `layers` of the model: so many at least, and a few more.
        let mut pages = self.kv_pages + (room / page) as usize * self.mtp.layers.max(1);
        while self.with_pages(pages + 1).own_peak() <= self.ceiling {
            pages += 1;
        }
        while pages > 0 && self.with_pages(pages).own_peak() > self.ceiling {
            pages -= 1;
        }
        self.tokens_of(pages)
    }

    /// What the log says of it, one line.
    pub fn line(&self) -> String {
        let mib = |bytes: u64| bytes as f64 / MIB;
        let m = &self.mtp;
        let asked = match self.min_capacity {
            Some(floor) => format!("at least {floor} asked"),
            None => "no --min-capacity".into(),
        };
        let mut line = format!(
            "MTP plan: KV {} pages, {} tokens ({asked}); MTP layer {:.1} MiB, draft head {:.1} \
             MiB, its KV {} pages {:.1} MiB, buffers {:.1} MiB;",
            self.kv_pages,
            self.kv_tokens,
            mib(m.weights as u64),
            mib(m.head as u64),
            m.pages,
            mib((m.pages * m.page_bytes) as u64),
            mib(m.buffers as u64),
        );
        for g in &self.graphs {
            let _ = write!(
                line,
                " graphs of {} {} x {:.1} MiB {}{},",
                g.name,
                g.most,
                mib(g.bytes),
                match g.measured {
                    true => "measured on a 4060 Ti",
                    false => "assumed",
                },
                match g.without_layer {
                    true => ", also without the layer",
                    false => "",
                },
            );
        }
        let _ = write!(
            line,
            " first launches {:.1} MiB assumed; the layer adds {:.1} MiB; the main card holds {:.1} \
             MiB now, other programs {:.1} of it at the start, and {:.1} MiB at its peak, this \
             server {:.1} of it, of {:.1} (ceiling {:.1})",
            mib(self.first_launches),
            mib(self.added()),
            mib(self.used),
            mib(self.others),
            mib(self.peak()),
            mib(self.own_peak()),
            mib(self.card),
            mib(self.ceiling)
        );
        line
    }

    /// Refuses a plan by its cause. What this server alone asks for (more tokens of a given
    /// `--min-capacity` than any pages hold under the ceiling, a peak over it, too few tokens of
    /// `--kv-pages`) is the same at the next try: exit code 10. What other programs hold now may be
    /// gone then: 12, also for too few tokens of pages that came from the room on the card, now or
    /// after giving some back, and for a layer that `free` bytes cannot load. Without
    /// `--min-capacity` no number of tokens is a cause: a peak over the ceiling names the pages
    /// that fit.
    pub fn check(&self, free: u64) -> Result<(), Failure> {
        let mib = |bytes: u64| bytes as f64 / MIB;
        if let Some(floor) = self.min_capacity {
            let most = self.most_tokens();
            if most < floor {
                return Err(Failure::new(
                    Code::Config,
                    format!(
                        "--mtp: pages of the model hold at most {most} tokens beside the layer \
                         under the ceiling of {:.0} MiB, with nothing else on the card: fewer \
                         than the {floor} of --min-capacity",
                        mib(self.ceiling),
                    ),
                ));
            }
            if self.kv_tokens < floor {
                let code = match self.pages_given {
                    true => Code::Config,
                    false => Code::Memory,
                };
                return Err(Failure::new(
                    code,
                    format!(
                        "--mtp: the KV pages hold {} tokens, fewer than the {floor} of \
                         --min-capacity",
                        self.kv_tokens
                    ),
                ));
            }
        }
        if self.own_peak() > self.ceiling && self.others_in_the_way() {
            return Err(Failure::new(
                Code::Memory,
                format!(
                    "--mtp: the KV pages that fit beside the {:.0} MiB that other programs held of \
                     the main card when the server started are too few for --context or \
                     --min-capacity; without those programs enough would fit",
                    mib(self.others)
                ),
            ));
        }
        if self.own_peak() > self.ceiling {
            let pages = match (self.pages_that_fit(), self.min_capacity) {
                (Pages::Fit(pages, tokens), _) => {
                    let alone = match self.with_pages(pages).peak() > self.ceiling {
                        true => ", with nothing else on the card",
                        false => "",
                    };
                    format!("--kv-pages {pages} would fit, with {tokens} tokens{alone}")
                }
                (Pages::Floor, Some(floor)) => {
                    format!("no --kv-pages fits with the {floor} tokens of --min-capacity")
                }
                (Pages::Context, _) => format!(
                    "no --kv-pages fits one request of the {} tokens of --context (as given, or \
                     the default), which takes {} pages. Fewer --sessions, a smaller --context \
                     or a higher --card-ceiling-mib may leave room",
                    self.context, self.context_pages
                ),
                _ => "no --kv-pages fits".into(),
            };
            return Err(Failure::new(
                Code::Config,
                format!(
                    "--mtp: this server would hold {:.0} MiB of the main card at its peak, more \
                     than its {:.0}. {pages}",
                    mib(self.own_peak()),
                    mib(self.ceiling),
                ),
            ));
        }
        if self.peak() > self.ceiling {
            // Pages that were asked for stay as they are at every start, and so may the others.
            let fewer = match self.pages_that_fit() {
                Pages::Fit(pages, tokens)
                    if self.pages_given && self.with_pages(pages).peak() <= self.ceiling =>
                {
                    format!(". --kv-pages {pages} would fit beside them, with {tokens} tokens")
                }
                _ => String::new(),
            };
            return Err(Failure::new(
                Code::Memory,
                format!(
                    "--mtp: the main card would hold {:.0} MiB at its peak, more than its {:.0}: \
                     other programs held {:.0} MiB of it when the server started{fewer}",
                    mib(self.peak()),
                    mib(self.ceiling),
                    mib(self.others)
                ),
            ));
        }
        let own = self.mtp.pages + self.loaded_pages;
        let least = MtpBytes::pages_for(self.context_pages, self.mtp.layers);
        if own < least {
            // Such a request would run, and draft nothing. The program does not get here: it has
            // refused pages of the model that do not hold the context, and those of the layer
            // follow from them. This holds for whoever attaches a layer without asking that.
            return Err(Failure::new(
                Code::Config,
                format!(
                    "--mtp: the layer has {own} KV pages, and one request of the {} tokens of \
                     --context takes {least}: {:.0} MiB are missing. It gets one for every {} \
                     --kv-pages",
                    self.context,
                    mib((least - own) as u64 * self.mtp.page_bytes as u64),
                    self.mtp.layers
                ),
            ));
        }
        let load = self.mtp.total() as u64;
        if load > free {
            return Err(Failure::new(
                Code::Memory,
                format!(
                    "--mtp: the layer needs {:.0} MiB to load, and {:.0} are free now",
                    mib(load),
                    mib(free)
                ),
            ));
        }
        Ok(())
    }
}

/// Loads the MTP layer behind `model` with `load`, which gets the pages of the plan, once the plan
/// says it fits: the real layer of the checkpoint, or a made-up one in tests, which says the bytes
/// of its `weights`. Before the kept prefixes. Where nobody said how many pages the model has, it may
/// have fewer afterwards ([`Plan::pages_to_keep`]). What it plans and finds goes to `say`, also when
/// it refuses.
pub fn attach(
    model: &mut Model<'_>,
    flags: &Flags,
    serving: Serving,
    weights: Option<usize>,
    load: impl FnOnce(&Model<'_>, usize) -> rllm_runtime::Result<Mtp>,
    mut say: impl FnMut(String),
) -> Result<(), Failure> {
    let fail = |e: RuntimeError| Failure::new(Code::of(&e), format!("--mtp: {e}"));
    let mut plan = Plan::new(model, flags, serving, weights)?;
    say(plan.line());
    // Again if the card holds more by then. Every time there are fewer pages, so it ends.
    while let Some(pages) = plan.pages_to_keep() {
        model.shrink_kv(pages).map_err(fail)?;
        say(plan.fewer_pages(pages));
        plan = Plan::new(model, flags, serving, weights)?;
        say(plan.line());
    }
    plan.check(model.free_bytes().map_err(fail)? as u64)?;
    let mtp = load(model, plan.mtp.pages).map_err(fail)?;
    model.attach_mtp(mtp).map_err(fail)?;
    model.set_draft_depth(flags.depth());
    model.set_read_share(flags.read_share());
    model
        .cap_graphs(flags.graphs(), flags.graphs())
        .map_err(fail)?;
    model.synchronize().map_err(fail)?;
    // What it took now, against the plan: buffers of windows and of kept rows come later.
    let free = model.free_bytes().map_err(fail)? as u64;
    let took = (plan.card - free.min(plan.card)).saturating_sub(plan.used);
    let mtp = model.mtp().expect("attached");
    let [weights, pages, buffers] = mtp.card_bytes();
    let mib = |bytes: usize| bytes as f64 / MIB;
    // The share as the governor has it, not as the flag says it.
    say(format!(
        "MTP layer: {:.1} MiB of weights and draft head, {:.1} MiB of pages, {:.1} MiB of buffers, \
         {:.1} MiB taken of the card; at most {} tokens a round, {} head, {} graphs of windows \
         and of drafts, read share {}",
        mib(weights),
        mib(pages),
        mib(buffers),
        took as f64 / MIB,
        flags.depth() + 1,
        flags.head(),
        flags.graphs(),
        mtp.governor().read_share(),
    ));
    // With what it really took, as the plan does with what it planned.
    let mut measured = plan.as_loaded(took, buffers);
    if let Some(pages) = measured.pages_to_keep() {
        model.shrink_kv(pages).map_err(fail)?;
        say(measured.fewer_pages(pages));
        measured = measured.after_shrink(pages);
    }
    say(format!("MTP plan as loaded: {}", measured.line()));
    measured.check(u64::MAX)
}

/// What the caches of graphs hold, for the log: once the server ends, so that a run on another card
/// gives the bytes there.
pub fn graphs_line(model: &Model<'_>) -> String {
    let g = model.graph_counts();
    let mib = |bytes: usize| bytes as f64 / MIB;
    let ms = |time: std::time::Duration| time.as_secs_f64() * 1e3;
    let mut line = String::from("MTP graphs:");
    let kinds = [
        ("plain steps", g.plain),
        ("kept steps", g.kept),
        ("windows", g.windows),
        ("commits", g.commits),
        ("drafts", g.drafts),
    ];
    for (name, held) in kinds {
        let Held {
            held,
            bytes,
            most_bytes,
            recorded,
            evicted,
            recording,
            unrecorded,
        } = held;
        let _ = write!(
            line,
            " {name} {held} held, {recorded} recorded, {evicted} went, {:.1} MiB held as the \
             driver gave it, {:.1} MiB at most, {:.0} ms of recording",
            mib(bytes),
            mib(most_bytes),
            ms(recording)
        );
        if name == "drafts" {
            let _ = write!(line, ", {unrecorded} ran without one the first time");
        }
        line.push(';');
    }
    let kept = model.kept_bytes();
    let _ = write!(
        line,
        " kept steps take {:.1} MiB at most for one graph, so {KEPT_GRAPHS} take {:.1} MiB",
        mib(kept.largest),
        mib(KEPT_GRAPHS * kept.largest)
    );
    line
}

/// The rounds that recorded nothing, a line for each mix of depths that ran: how many, what their
/// drafts and the rest took on average, and what the tables of the governor give for them before
/// their scales. Then the same for the rounds beside the reading of a prompt, marked `reading`, and
/// what the governor goes by at the end. For the log when the server ends, to judge the tables on
/// the card that ran, and to see what held the drafts back.
pub fn rounds_lines(model: &Model<'_>) -> Vec<String> {
    let Some(report) = model.draft_report() else {
        return Vec::new();
    };
    lines_of_rounds(&report.stats, report.scales, report.stall)
}

/// The log has at most one line of a stall for every so much time, however many episodes of either
/// kind come: `rllm:mtp_stall_episodes_total` counts every one of them by its kind, and the line at
/// the end says them all.
pub const STALL_LOG_EVERY: Duration = Duration::from_secs(600);

/// Which episodes of a stall ([`Stall`]) the log has heard of, and when it last had a line of one.
#[derive(Debug, Default)]
pub struct StallLog {
    seen: u64,
    said: Option<Instant>,
    /// Episodes since the last line that had none of their own.
    unsaid: u64,
}

impl StallLog {
    /// The line for the episodes that began since the last call, if there are any and the last line
    /// was [`STALL_LOG_EVERY`] or longer before `now`. None without an MTP layer. Only counts and
    /// the scales of the governor: nothing that a client sent.
    pub fn line(&mut self, report: Option<&DraftReport>, now: Instant) -> Option<String> {
        let stall = report?.stall;
        // Episodes of both kinds: one limit for the process.
        let episodes = stall.episodes + stall.shares;
        let new = episodes.checked_sub(self.seen).filter(|&n| n > 0)?;
        self.seen = episodes;
        if self
            .said
            .is_some_and(|at| now.duration_since(at) < STALL_LOG_EVERY)
        {
            self.unsaid += new;
            return None;
        }
        let began = stall.began?;
        let unsaid = std::mem::take(&mut self.unsaid) + new - 1;
        self.said = Some(now);
        let Scales {
            pace,
            draft,
            plain,
            hold,
            idle,
            read_share,
        } = began.scales;
        let (capable, sessions) = (began.capable, began.sessions);
        let what = match began.kind {
            StallKind::Run => format!(
                "more than {STALL} rounds in a row outside a read in which {capable} of {sessions} \
                 sessions could draft and none did"
            ),
            StallKind::Share => format!(
                "{} of the last {SHARE_WINDOW} rounds outside a read in which a session could draft \
                 held back by the scales, which the tables would have drafted; {capable} of \
                 {sessions} sessions could draft",
                began.share,
            ),
        };
        Some(format!(
            "MTP STALL {} episode {}: {what}; pace {pace:.3}, draft scale {draft:.3}, plain scale \
             {plain:.3}, hold {hold} rounds, {idle} idle; read share {read_share}; {unsaid} more \
             episodes since the last such line, at most one every {} s",
            began.kind.name(),
            began.episode,
            STALL_LOG_EVERY.as_secs(),
        ))
    }
}

/// As [`rounds_lines`], of what the model counted and its governor goes by.
fn lines_of_rounds(stats: &DraftStats, scales: Scales, stall: Stall) -> Vec<String> {
    let ms = |time: std::time::Duration, n: u64| time.as_secs_f64() * 1e3 / n.max(1) as f64;
    let alone = stats.mixes.iter().map(|mix| ("", mix));
    let beside = stats.read_mixes.iter().map(|mix| (" reading", mix));
    let mut lines: Vec<String> = alone
        .chain(beside)
        .map(|(mark, (&[sessions, drafting, steps, drafts], times))| {
            let [draft, rest] = Governor::table_ms(sessions, steps, drafts);
            format!(
                "MTP ROUNDS{mark} sessions {sessions} drafting {drafting} steps {steps} drafts \
                 {drafts}: {} rounds, drafts {:.3} ms, the rest {:.3} ms; the tables {draft:.3} \
                 and {rest:.3} ms",
                times.rounds,
                ms(times.draft, times.rounds),
                ms(times.rest, times.rounds),
            )
        })
        .collect();
    let Scales {
        pace,
        draft,
        plain,
        hold,
        idle,
        read_share,
    } = scales;
    lines.push(format!(
        "MTP SCALES pace {pace:.3}, draft scale {draft:.3}, plain scale {plain:.3}, hold {hold} \
         rounds, {idle} idle; read share {read_share}; {} rounds beside a read, {:.3} s waited \
         there, {} held, {} held all, {} looks",
        stats.reading,
        stats.read_wait.as_secs_f64(),
        stats.held,
        stats.held_all,
        stats.looks,
    ));
    lines.push(format!(
        "MTP STALLS {} runs of more than {STALL} rounds in a row outside a read in which a session \
         could draft and none did, the longest {} rounds, {} now; {} windows of {SHARE_WINDOW} such \
         rounds with {} thousandths or more held back by the scales, which the tables would have \
         drafted, {} in the last, {} at most",
        stall.episodes,
        stall.most,
        stall.rounds,
        stall.shares,
        SHARE_HIGH,
        stall.share,
        stall.most_share,
    ));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_runtime::{governor::StallStart, model::MixTimes};
    use std::time::Duration;

    fn flags(line: &str) -> Option<Flags> {
        let mut flags = Flags::default();
        let mut words = line.split_whitespace().map(String::from);
        while let Some(flag) = words.next() {
            flags.take(&flag, || words.next())??;
        }
        Some(flags)
    }

    #[test]
    fn the_flags_of_the_layer_need_mtp_and_have_defaults() {
        let off = flags("").unwrap();
        assert!(!off.on && off.check().is_ok());
        let on = flags("--mtp").unwrap();
        assert_eq!(
            (on.depth(), on.head(), on.graphs()),
            (3, DraftHead::TwoBit, 16)
        );
        let all = flags(
            "--mtp --mtp-depth 0 --draft-head bf16 --mtp-graphs 8 --min-capacity 716748 \
             --card-ceiling-mib 48140",
        )
        .unwrap();
        assert!(all.check().is_ok());
        assert_eq!(
            (all.depth(), all.head(), all.graphs()),
            (0, DraftHead::Bf16, 8)
        );
        assert_eq!(
            (all.min_capacity, all.ceiling_mib),
            (Some(716_748), Some(48_140))
        );
        for bad in [
            "--mtp-depth 4",
            "--draft-head 4bit",
            "--mtp-graphs 0",
            "--min-capacity x",
            // Its bytes would not fit in 64 bits.
            "--card-ceiling-mib 17592186044416",
        ] {
            assert!(flags(bad).is_none(), "{bad}");
        }
        assert!(flags("--card-ceiling-mib 17592186044415").is_some());
        for alone in ["--mtp-depth 2", "--draft-head fp8", "--min-capacity 5"] {
            assert!(flags(alone).unwrap().check().is_err(), "{alone}");
        }
    }

    /// `--mtp-read-share`: the share of the runtime unless given, any share of 0 or more, and
    /// nothing without `--mtp`. What the governor then has is said by `MTP layer: ...`
    /// (`gpu_the_read_share_reaches_the_governor`).
    #[test]
    fn the_read_share_is_the_runtimes_unless_given() {
        let on = flags("--mtp").unwrap();
        assert_eq!((on.read_share, on.read_share()), (None, READ_SHARE));
        let shares = [
            ("0", 0.),
            ("-0", 0.),
            ("0.25", 0.25),
            ("2", 2.),
            (" 0.5 ", 0.5),
        ];
        for (given, share) in shares {
            let mut taken = Flags::default();
            let parsed = taken.take("--mtp-read-share", || Some(given.to_string()));
            assert_eq!(parsed, Some(Some(())), "{given:?}");
            assert_eq!(taken.read_share(), share, "{given:?}");
            assert!(taken.read_share().is_sign_positive(), "{given:?}");
        }
        let all = flags("--mtp --mtp-depth 2 --mtp-read-share 0.125").unwrap();
        assert!(all.check().is_ok());
        assert_eq!((all.depth(), all.read_share()), (2, 0.125));
        for bad in ["-0.01", "-1", "NaN", "nan", "inf", "-inf", "1e39", "x", ""] {
            let mut taken = Flags::default();
            let parsed = taken.take("--mtp-read-share", || Some(bad.to_string()));
            assert_eq!(parsed, Some(None), "{bad:?}");
            assert_eq!(taken.read_share, None, "{bad:?}");
        }
        assert_eq!(
            Flags::default().take("--mtp-read-share", || None),
            Some(None)
        );
        let alone = flags("--mtp-read-share 0.1").unwrap().check().unwrap_err();
        assert!(alone.contains("--mtp-read-share need --mtp"), "{alone}");
        assert!(Flags::USAGE.contains("--mtp-read-share F"));
    }

    /// What the server logs as it stops: the lines of the rounds apart from a read as before, then
    /// those beside one, then what the governor goes by.
    #[test]
    fn the_lines_at_the_end_say_the_rounds_beside_a_read_and_the_scales() {
        let ms = Duration::from_millis;
        let mut stats = DraftStats {
            reading: 9,
            read_wait: ms(1500),
            held: 12,
            held_all: 4,
            looks: 2,
            ..DraftStats::default()
        };
        let times = |rounds, draft, rest| MixTimes {
            rounds,
            draft: ms(draft),
            rest: ms(rest),
        };
        stats.mixes.insert([2, 1, 3, 3], times(4, 6, 40));
        stats.read_mixes.insert([2, 0, 0, 0], times(5, 0, 50));
        stats.read_mixes.insert([2, 2, 1, 2], times(3, 3, 33));
        let scales = Scales {
            pace: 1.25,
            draft: 0.5,
            plain: 2.,
            hold: 128,
            idle: 70,
            read_share: 0.125,
        };
        let stall = Stall {
            episodes: 3,
            rounds: 17,
            most: 4_000,
            shares: 2,
            share: 3_900,
            most_share: 4_090,
            ..Stall::default()
        };
        let lines = lines_of_rounds(&stats, scales, stall);
        let table = |sessions, steps, drafts| Governor::table_ms(sessions, steps, drafts);
        let [d, r] = table(2, 3, 3);
        let [rd, rr] = table(2, 0, 0);
        let [sd, sr] = table(2, 1, 2);
        assert_eq!(
            lines,
            [
                format!(
                    "MTP ROUNDS sessions 2 drafting 1 steps 3 drafts 3: 4 rounds, drafts 1.500 ms, \
                     the rest 10.000 ms; the tables {d:.3} and {r:.3} ms"
                ),
                format!(
                    "MTP ROUNDS reading sessions 2 drafting 0 steps 0 drafts 0: 5 rounds, drafts \
                     0.000 ms, the rest 10.000 ms; the tables {rd:.3} and {rr:.3} ms"
                ),
                format!(
                    "MTP ROUNDS reading sessions 2 drafting 2 steps 1 drafts 2: 3 rounds, drafts \
                     1.000 ms, the rest 11.000 ms; the tables {sd:.3} and {sr:.3} ms"
                ),
                "MTP SCALES pace 1.250, draft scale 0.500, plain scale 2.000, hold 128 rounds, \
                 70 idle; read share 0.125; 9 rounds beside a read, 1.500 s waited there, 12 held, \
                 4 held all, 2 looks"
                    .to_string(),
                "MTP STALLS 3 runs of more than 1024 rounds in a row outside a read in which a \
                 session could draft and none did, the longest 4000 rounds, 17 now; 2 windows of \
                 4096 such rounds with 900 thousandths or more held back by the scales, which the \
                 tables would have drafted, 3900 in the last, 4090 at most"
                    .to_string(),
            ]
        );
    }

    /// A report of the drafts after `episodes` episodes of a stall that are runs, the last of which
    /// began with `capable` of `sessions` sessions that could draft.
    fn stalled(episodes: u64, sessions: usize, capable: usize) -> DraftReport {
        stalled_by(episodes, 0, StallKind::Run, sessions, capable)
    }

    /// As [`stalled`], with `runs` and `shares` episodes of each kind; the last of `kind`.
    fn stalled_by(
        runs: u64,
        shares: u64,
        kind: StallKind,
        sessions: usize,
        capable: usize,
    ) -> DraftReport {
        let episode = match kind {
            StallKind::Run => runs,
            StallKind::Share => shares,
        };
        let scales = Scales {
            pace: 1.5,
            draft: 4.,
            plain: 0.25,
            hold: 512,
            idle: 1_025,
            read_share: 0.03,
        };
        let began = (episode > 0).then_some(StallStart {
            kind,
            episode,
            sessions,
            capable,
            share: 3_700,
            scales,
        });
        DraftReport {
            stall: Stall {
                episodes: runs,
                rounds: STALL + 1,
                most: STALL + 1,
                shares,
                share: 3_700,
                began,
                ..Stall::default()
            },
            ..DraftReport::default()
        }
    }

    /// One line when an episode begins, then none for ten minutes of the clock however many come;
    /// the next line says how many it left out. Every episode is counted all the same.
    #[test]
    fn the_log_says_a_stall_once_in_ten_minutes_at_most() {
        let mut log = StallLog::default();
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        assert_eq!(log.line(Some(&stalled(0, 0, 0)), at(0)), None);
        let first = log.line(Some(&stalled(1, 3, 2)), at(1)).expect("a line");
        assert_eq!(
            first,
            "MTP STALL run episode 1: more than 1024 rounds in a row outside a read in which 2 of 3 \
             sessions could draft and none did; pace 1.500, draft scale 4.000, plain scale 0.250, \
             hold 512 rounds, 1025 idle; read share 0.03; 0 more episodes since the last such \
             line, at most one every 600 s"
        );
        // The same episode is not said again, nor are new ones within ten minutes.
        assert_eq!(log.line(Some(&stalled(1, 3, 2)), at(2)), None);
        for (n, s) in [(2, 60), (5, 300), (6, 600)] {
            assert_eq!(
                log.line(Some(&stalled(n, 4, 4)), at(s)),
                None,
                "{n} at {s} s"
            );
        }
        // Ten minutes after the line, nothing new: nothing to say.
        assert_eq!(log.line(Some(&stalled(6, 4, 4)), at(601)), None);
        let next = log.line(Some(&stalled(7, 4, 1)), at(602)).expect("a line");
        assert!(
            next.starts_with("MTP STALL run episode 7: ") && next.contains(" 1 of 4 sessions "),
            "{next}"
        );
        assert!(
            next.contains("; 5 more episodes since the last such line"),
            "{next}"
        );
        assert_eq!(log.line(Some(&stalled(8, 4, 4)), at(1201)), None);
        assert!(log.line(Some(&stalled(9, 4, 4)), at(1202)).is_some());
    }

    /// Episodes of the share have a line of their own kind, under the same limit as runs: a run
    /// within ten minutes of a share has none, and the next line counts it.
    #[test]
    fn the_log_says_a_stall_of_the_share_by_its_kind_under_the_same_limit() {
        let mut log = StallLog::default();
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let share = |runs, shares| stalled_by(runs, shares, StallKind::Share, 2, 1);
        let first = log.line(Some(&share(0, 1)), at(1)).expect("a line");
        assert_eq!(
            first,
            "MTP STALL share episode 1: 3700 of the last 4096 rounds outside a read in which a \
             session could draft held back by the scales, which the tables would have drafted; 1 \
             of 2 sessions could draft; pace 1.500, draft scale 4.000, plain scale 0.250, hold 512 \
             rounds, 1025 idle; read share 0.03; 0 more episodes since the last such line, at most \
             one every 600 s"
        );
        let run = stalled_by(1, 1, StallKind::Run, 2, 1);
        assert_eq!(log.line(Some(&run), at(300)), None);
        let next = log.line(Some(&share(1, 2)), at(602)).expect("a line");
        assert!(
            next.starts_with("MTP STALL share episode 2: ")
                && next.contains("; 1 more episodes since the last such line"),
            "{next}"
        );
        // A run after it, in its own words.
        let run = stalled_by(2, 2, StallKind::Run, 2, 1);
        let last = log.line(Some(&run), at(1203)).expect("a line");
        assert!(
            last.starts_with("MTP STALL run episode 2: more than 1024 "),
            "{last}"
        );
    }

    /// Without an MTP layer there is no report, and nothing to say. That nothing is counted where
    /// no session can draft is `rounds_in_which_nobody_can_draft_make_no_stall` of the runtime.
    #[test]
    fn without_the_layer_no_stall_is_said() {
        let mut log = StallLog::default();
        assert_eq!(log.line(None, Instant::now()), None);
    }

    #[test]
    fn flags_that_can_never_be_met_are_refused_before_anything_loads() {
        let target = flags("--mtp --min-capacity 716748 --card-ceiling-mib 48140").unwrap();
        let weights = Some(35_000 << 20);
        assert!(target.check_before_loading(4, 262_144, weights).is_ok());
        let floor = target
            .check_before_loading(2, 262_144, weights)
            .unwrap_err();
        assert_eq!(floor.code, Code::Config);
        assert!(floor.why.contains("--min-capacity 716748"), "{}", floor.why);
        let low = flags("--mtp --card-ceiling-mib 30000").unwrap();
        let below = low.check_before_loading(4, 262_144, weights).unwrap_err();
        assert_eq!(below.code, Code::Config);
        assert!(below.why.contains("below the 35000 MiB"), "{}", below.why);
        // Without the headers nothing is said of the weights.
        assert!(low.check_before_loading(4, 262_144, None).is_ok());
        // Above the weights, below them with the graphs and the first launches: no page helps.
        let fixed: u64 = graph_caches(4, 262_144, GRAPHS)
            .iter()
            .map(Graphs::total)
            .sum();
        let least = (35_000 << 20) + fixed + FIRST_LAUNCHES;
        let tight = |mib: u64| {
            let flags = flags(&format!("--mtp --card-ceiling-mib {mib}")).unwrap();
            flags.check_before_loading(4, 262_144, weights)
        };
        let over = tight((least >> 20) - 1).unwrap_err();
        assert_eq!(over.code, Code::Config);
        assert!(
            over.why
                .starts_with("--mtp: this server would hold at least")
                && over.why.ends_with("no --kv-pages fits"),
            "{}",
            over.why
        );
        // The ceiling has its unit.
        let ceiling = format!("more than its {} MiB:", (least >> 20) - 1);
        assert!(over.why.contains(&ceiling), "{}", over.why);
        assert!(tight(least.div_ceil(1 << 20)).is_ok());
    }

    #[test]
    fn caches_are_sized_from_the_sessions_and_the_context() {
        assert_eq!(regimes(2_048), 1);
        // 1,024 groups, then 2,048 and so on to 65,536.
        assert_eq!(regimes(262_144), 8);
        // And on to 262,144.
        assert_eq!(regimes(1_048_576), 10);
        let caches = graph_caches(4, 262_144, 16);
        let most: Vec<usize> = caches.iter().map(|g| g.most).collect();
        assert_eq!(most, [32, KEPT_GRAPHS, 16, 16, 16]);
        let one = graph_caches(1, 4_096, 16);
        assert_eq!(
            one.iter().map(|g| g.most).collect::<Vec<_>>(),
            [2, 2, 8, 4, 16]
        );
    }

    /// `--mtp --card-ceiling-mib 48140`, as the reference machine was started for the measurement.
    fn target_flags() -> Flags {
        Flags {
            on: true,
            ceiling_mib: Some(48_140),
            ..Flags::default()
        }
    }

    const PAGE: u64 = 2 << 20;

    /// The main card of the reference machine, RTX PRO 5000, with KV in FP8: 3,888 pages for
    /// 743,953 tokens by default, the MTP layer of the checkpoint, 912,139,776 bytes, the 2-bit
    /// head, four sessions of 262,144 tokens. `used_mib` is what the card is taken to hold once the
    /// model is open with its 3,888 pages: the 46,248 MiB peak of today's server less what grew in
    /// it while it served. Nothing else is on the card. With other `pages` it is a start with
    /// `--kv-pages`, made as the server makes it: the model holds so many pages more or fewer, and
    /// the layer has its share of them.
    fn target(pages: usize, used_mib: u64) -> Plan {
        let card = 48_935 << 20;
        let used = ((used_mib << 20) + pages as u64 * PAGE) - 3_888 * PAGE;
        let mtp = MtpBytes {
            weights: 912_139_776,
            head: DraftHead::TwoBit.card_bytes(248_320),
            pages: MtpBytes::pages_for(pages, 10),
            page_bytes: PAGE as usize,
            layers: 10,
            buffers: 33 << 20,
        };
        let serving = Serving {
            sessions: 4,
            context: 262_144,
            pages_given: pages != 3_888,
            others: 0,
        };
        // As many bytes as give the 743,953 tokens of 3,888 pages.
        let block = 22_446_085;
        let plan = Plan::of(
            [card, card - used],
            [pages, block],
            mtp,
            &target_flags(),
            serving,
        );
        assert_eq!(plan.tokens_of(3_888), 743_953);
        plan
    }

    /// Today's server holds its graphs of plain steps by its peak: 32 of them at most.
    fn used_by_the_model() -> u64 {
        46_248 - (graph_caches(4, 262_144, GRAPHS)[0].total() >> 20)
    }

    /// What the layer takes when it loads, as planned, with `buffers` of its buffers.
    fn as_planned(plan: &Plan, buffers: usize) -> Plan {
        let m = &plan.mtp;
        let took = m.weights + m.head + m.pages * m.page_bytes + buffers;
        plan.as_loaded(took as u64, buffers)
    }

    #[test]
    fn a_plan_refuses_by_cause() {
        // 122.2 MiB, as measured.
        assert_eq!(DraftHead::TwoBit.card_bytes(248_320), 128_133_120);
        let mib = |bytes: u64| bytes as f64 / MIB;
        for pages in [3_888, 3_750] {
            let plan = target(pages, used_by_the_model());
            println!("TARGET {pages} {}", plan.line());
        }
        let plan = target(3_888, used_by_the_model());
        let line = plan.line();
        assert!(
            line.contains("KV 3888 pages, 743953 tokens (no --min-capacity)"),
            "{line}"
        );
        // 138 pages of the model fewer, and 14 of the layer: each counted once.
        let fewer = target(3_750, used_by_the_model());
        assert_eq!(plan.used - fewer.used, 138 * PAGE);
        assert_eq!(plan.added() - fewer.added(), 14 * PAGE);
        assert_eq!(plan.peak() - fewer.peak(), 152 * PAGE);
        assert_eq!(plan.with_pages(3_750), fewer);
        // The start with `--card-ceiling-mib`: what the refusal suggests, and what a start with it
        // plans.
        match plan.check(u64::MAX) {
            Ok(()) => println!("TARGET default: fits, {:.1} MiB", mib(plan.own_peak())),
            Err(why) => {
                println!("TARGET default: {}", why.why);
                if let Pages::Fit(pages, _) = plan.pages_that_fit() {
                    let fresh = target(pages, used_by_the_model());
                    let loaded = as_planned(&fresh, fresh.mtp.buffers);
                    println!(
                        "TARGET --kv-pages {pages}: {:.1} MiB at its peak, as loaded {:.1}, {}",
                        mib(fresh.own_peak()),
                        mib(loaded.own_peak()),
                        match loaded.check(u64::MAX) {
                            Ok(()) => "passes".into(),
                            Err(e) => e.why,
                        }
                    );
                }
            }
        }
        // Room on the card, or not: what this server alone asks for decides.
        let room = Plan {
            ceiling: 64 << 30,
            card: 64 << 30,
            ..target(3_888, 40_000)
        };
        assert!(room.check(4 << 30).is_ok(), "{}", room.line());
        // Not free now: maybe at the next try.
        assert_eq!(room.check(1 << 30).unwrap_err().code, Code::Memory);
        // Over the ceiling with what other programs hold now: maybe at the next try. Alone it fits.
        let busy = Plan {
            used: room.used + (20 << 30),
            others: 20 << 30,
            ceiling: room.own_peak() + (1 << 30),
            ..room.clone()
        };
        assert!(busy.own_peak() <= busy.ceiling && busy.peak() > busy.ceiling);
        let why = busy.check(4 << 30).unwrap_err();
        assert_eq!(why.code, Code::Memory, "{}", why.why);
        assert!(
            why.why.contains("other programs held 20480 MiB"),
            "{}",
            why.why
        );
        // Over it alone: the same every time, and the pages that would fit say so, with no floor
        // that nobody asked for.
        let over = Plan {
            ceiling: room.own_peak() - (100 << 20),
            ..room.clone()
        };
        let why = over.check(4 << 30).unwrap_err();
        assert_eq!(why.code, Code::Config, "{}", why.why);
        let Pages::Fit(pages, tokens) = over.pages_that_fit() else {
            panic!("{:?}", over.pages_that_fit());
        };
        assert!(
            why.why.starts_with("--mtp: this server would hold"),
            "{}",
            why.why
        );
        let fit = format!("--kv-pages {pages} would fit, with {tokens} tokens");
        assert!(why.why.contains(&fit), "{}", why.why);
        assert!(!why.why.contains("--min-capacity"), "{}", why.why);
        // With a floor that those pages hold, the same.
        let floor = Plan {
            min_capacity: Some(600_000),
            ..over.clone()
        };
        let why = floor.check(4 << 30).unwrap_err();
        assert_eq!(why.code, Code::Config, "{}", why.why);
        assert!(why.why.contains(&fit), "{}", why.why);
        // Too few tokens: a flag that asked for fewer pages is wrong, the card is not.
        let small = Plan {
            ceiling: 64 << 30,
            card: 64 << 30,
            min_capacity: Some(716_748),
            ..target(3_700, 40_000)
        };
        let why = small.check(4 << 30).unwrap_err();
        assert_eq!(why.code, Code::Config);
        assert!(why.why.contains("--min-capacity"), "{}", why.why);
        // Without a floor those pages are what was asked for.
        let none = Plan {
            min_capacity: None,
            ..small.clone()
        };
        assert!(none.check(4 << 30).is_ok());
        // Pages that came from the room on the card: with less held by others there are more.
        let room_now = Plan {
            pages_given: false,
            ..small.clone()
        };
        assert_eq!(room_now.check(4 << 30).unwrap_err().code, Code::Memory);
        // A floor that no pages reach under the ceiling, even on an empty card: never.
        let never = Plan {
            min_capacity: Some(5_000_000),
            ..room_now
        };
        assert!(never.most_tokens() < 5_000_000);
        let why = never.check(4 << 30).unwrap_err();
        assert_eq!(why.code, Code::Config, "{}", why.why);
        assert!(
            why.why.contains("with nothing else on the card"),
            "{}",
            why.why
        );
    }

    /// Without `--kv-pages` a plan over its ceiling goes on with the most pages that fit, and passes
    /// the check with them. What `--kv-pages` asked for is refused as before.
    #[test]
    fn pages_that_nobody_asked_for_make_room_for_the_layer() {
        let over = Plan {
            pages_given: false,
            ..over_the_ceiling()
        };
        let Pages::Fit(most, tokens) = over.pages_that_fit() else {
            panic!("{:?}", over.pages_that_fit());
        };
        assert_eq!(over.pages_to_keep(), Some(most));
        let with = |pages| Plan {
            pages_given: false,
            ..over.with_pages(pages)
        };
        assert!(with(most).check(u64::MAX).is_ok());
        assert_eq!(with(most).pages_to_keep(), None);
        assert!(with(most + 1).peak() > over.ceiling);
        let given = Plan {
            pages_given: true,
            ..over.clone()
        };
        assert_eq!(given.pages_to_keep(), None);
        assert_eq!(given.check(u64::MAX).unwrap_err().code, Code::Config);
        // Other programs count: the default number of pages goes by what is free as well.
        let taken = 200 << 20;
        let busy = Plan {
            used: over.used + taken,
            others: taken,
            ..over.clone()
        };
        let fewer = busy.pages_to_keep().expect("fewer pages fit");
        assert!(fewer < most);
        let beside = |pages| busy.with_pages(pages).peak();
        assert!(beside(fewer) <= busy.ceiling && beside(fewer + 1) > busy.ceiling);
        // The pages that a refusal names pass beside the others too: a few MiB that a driver holds
        // for good would refuse them at every start.
        for held in [4 << 20, taken] {
            let given = Plan {
                used: over.used + held,
                others: held,
                pages_given: true,
                ..over.clone()
            };
            let Pages::Fit(pages, tokens) = given.pages_that_fit() else {
                panic!("{:?}", given.pages_that_fit());
            };
            assert!(pages < most, "{pages}");
            assert!(given.with_pages(pages).check(u64::MAX).is_ok());
            // One more fits alone and not beside them, and the refusal says what does.
            let why = given.with_pages(pages + 1).check(u64::MAX).unwrap_err();
            assert_eq!(why.code, Code::Memory, "{}", why.why);
            let beside = format!("--kv-pages {pages} would fit beside them");
            assert!(why.why.contains(&beside), "{}", why.why);
            let why = given.check(u64::MAX).unwrap_err();
            assert_eq!(why.code, Code::Config);
            let end = format!("--kv-pages {pages} would fit, with {tokens} tokens");
            assert!(why.why.ends_with(&end), "{}", why.why);
            // None beside the others holds the context: those that would with nothing else are named.
            let context = Plan {
                context_pages: most,
                ..given.clone()
            };
            let why = context.check(u64::MAX).unwrap_err();
            let end = format!(
                "--kv-pages {most} would fit, with {} tokens, with nothing else on the card",
                over.tokens_of(most)
            );
            assert!(why.why.ends_with(&end), "{}", why.why);
        }
        // Never fewer than one request of the context needs, nor than the tokens that were asked for.
        let need = |context_pages, min_capacity| Plan {
            context_pages,
            min_capacity,
            ..over.clone()
        };
        assert_eq!(need(most, Some(tokens)).pages_to_keep(), Some(most));
        // Pages enough but for what other programs hold: maybe at the next try, and no number of
        // pages is named, which would be refused beside them.
        for (context_pages, min_capacity) in [(most, None), (0, Some(tokens))] {
            let short = Plan {
                context_pages,
                min_capacity,
                ..busy.clone()
            };
            assert_eq!(short.pages_to_keep(), None);
            let why = short.check(u64::MAX).unwrap_err();
            assert_eq!(why.code, Code::Memory, "{}", why.why);
            assert!(why.why.contains("other programs held of"), "{}", why.why);
            assert!(!why.why.contains("--kv-pages"), "{}", why.why);
            // With --kv-pages it is the flag that is wrong, as before.
            let asked = Plan {
                context_pages,
                min_capacity,
                pages_given: true,
                ..busy.clone()
            };
            assert_eq!(asked.check(u64::MAX).unwrap_err().code, Code::Config);
        }
        for refused in [need(most + 1, None), need(0, Some(tokens + 1))] {
            assert_eq!(refused.pages_to_keep(), None);
            assert_eq!(refused.check(u64::MAX).unwrap_err().code, Code::Config);
        }
    }

    /// A layer that took more than was planned: the model gives back what is missing, page by page,
    /// and the pages of the layer stay.
    #[test]
    fn a_layer_that_took_more_than_planned_gets_the_room_from_the_model() {
        let over = Plan {
            pages_given: false,
            ..over_the_ceiling()
        };
        let most = over.pages_to_keep().unwrap();
        let plan = Plan {
            pages_given: false,
            ..over.with_pages(most)
        };
        let planned = as_planned(&plan, plan.mtp.buffers);
        assert_eq!(planned.pages_to_keep(), None);
        let more = Plan {
            used: planned.used + (plan.ceiling - plan.peak()) + 3 * PAGE + 1,
            ..planned
        };
        assert_eq!(more.pages_to_keep(), Some(most - 4));
        let after = more.after_shrink(most - 4);
        assert_eq!(more.used - after.used, 4 * PAGE);
        assert_eq!(after.loaded_pages, more.loaded_pages);
        assert!(after.check(u64::MAX).is_ok(), "{}", after.line());
    }

    /// The layer opens a session it has no pages for without drafts, and only counts it: a start that
    /// could never draft for the longest request says so.
    #[test]
    fn a_layer_without_pages_for_the_context_is_refused() {
        let plan = |context_pages| Plan {
            context: 1_048_576,
            context_pages,
            ceiling: u64::MAX,
            ..target(3_888, used_by_the_model())
        };
        assert_eq!(plan(0).mtp.pages, 389);
        for fits in [plan(0), plan(3_200), plan(3_890)] {
            assert!(fits.check(u64::MAX).is_ok());
            assert!(as_planned(&fits, 0).check(u64::MAX).is_ok());
        }
        let short = plan(5_480);
        for plan in [as_planned(&short, 0), short] {
            let refused = plan.check(u64::MAX).unwrap_err();
            assert_eq!(refused.code, Code::Config);
            let says = "has 389 KV pages, and one request of the 1048576 tokens of --context takes \
                        548: 318 MiB are missing";
            assert!(refused.why.contains(says), "{}", refused.why);
        }
    }

    /// Where the context of this server was not told apart from what other programs hold, it is
    /// taken for [`CONTEXT_BYTES`], and that is said: a plan over its ceiling by itself by less than
    /// the context is refused with 10, not with the 12 on which a supervisor tries again. Where
    /// nothing is known, all of the card is this server's.
    #[test]
    fn a_context_not_told_apart_is_not_taken_for_the_others() {
        // Other programs hold 2 GiB, and the context of this server 106 MiB, as on the RTX 4060 Ti.
        let (others, context) = (2u64 << 30, 106u64 << 20);
        let found = |bytes, context_bytes| Others {
            ordinal: 0,
            total_bytes: 16 << 30,
            bytes,
            context_bytes,
        };
        let mut said = Vec::new();
        let told = others_held(Ok(found(others, Some(context))), |l| said.push(l));
        assert_eq!((told, said.len()), (others, 0));
        let untold = others_held(Ok(found(others + context, None)), |l| said.push(l));
        assert_eq!(untold, others + context - CONTEXT_BYTES);
        assert!(
            said[0].contains("not known apart from the context"),
            "{said:?}"
        );
        let error = Err(CudaError::Toolkit("no answer".into()));
        assert_eq!(others_held(error, |l| said.push(l)), 0);
        assert!(
            said[1].contains("not known (") && said[1].contains("no answer"),
            "{said:?}"
        );
        // This server alone holds 50 MiB more than its ceiling at its peak.
        let alone = Plan {
            ceiling: 64 << 30,
            card: 64 << 30,
            ..target(3_888, 40_000)
        };
        let on_the_card = |taken: u64| Plan {
            used: alone.used + others,
            others: taken,
            ceiling: alone.own_peak() - (50 << 20),
            ..alone.clone()
        };
        let code = |taken| on_the_card(taken).check(u64::MAX).unwrap_err().code;
        assert_eq!(code(told), Code::Config);
        assert_eq!(code(untold), Code::Config);
        assert_eq!(code(0), Code::Config);
        // The context taken for the others', as before: "others hold memory", on and on.
        assert_eq!(code(others + context), Code::Memory);
    }

    /// What [`Plan::pages_that_fit`] suggests passes the plan that a start with that `--kv-pages`
    /// makes, before the layer loads and after, and the plan with one page more does not; where
    /// nothing fits, it says why.
    #[test]
    fn the_suggested_pages_pass_the_plan() {
        let mut fitted = 0;
        for used in [44_000u64, 45_000, 45_960, 46_500, 47_000] {
            for floor in [
                None,
                Some(300_000),
                Some(600_000),
                Some(716_748),
                Some(740_000),
            ] {
                let plan = Plan {
                    min_capacity: floor,
                    ..target(3_888, used)
                };
                let at = format!("{used} MiB, floor {floor:?}");
                match plan.pages_that_fit() {
                    Pages::Fit(pages, tokens) => {
                        fitted += 1;
                        assert!(pages > 0 && pages <= plan.kv_pages);
                        // Started with them, as the server starts.
                        let fresh = Plan {
                            min_capacity: floor,
                            pages_given: true,
                            ..target(pages, used)
                        };
                        assert_eq!(plan.with_pages(pages), fresh, "{at}");
                        assert_eq!(fresh.kv_tokens, tokens);
                        assert_eq!(fresh.mtp.pages, pages.div_ceil(10));
                        let passes = |plan: &Plan, what: &str| {
                            plan.check(u64::MAX).unwrap_or_else(|e| {
                                panic!("{at}, {what}: {}\n{}", e.why, plan.line())
                            })
                        };
                        passes(&fresh, "fresh");
                        // Once the layer has loaded, with all or some of its buffers.
                        for buffers in [0, fresh.mtp.buffers / 2, fresh.mtp.buffers] {
                            let loaded = as_planned(&fresh, buffers);
                            assert_eq!(loaded.peak(), fresh.peak(), "{at}");
                            assert_eq!(loaded.with_pages(pages), loaded, "{at}");
                            passes(&loaded, "as loaded");
                        }
                        // Asked for as many tokens as those pages hold.
                        let tight = Plan {
                            min_capacity: Some(tokens),
                            ..fresh.clone()
                        };
                        passes(&tight, "tight");
                        passes(&as_planned(&tight, 0), "tight as loaded");
                        if pages < plan.kv_pages {
                            let more = target(pages + 1, used);
                            assert!(more.own_peak() > plan.ceiling, "{}", more.line());
                            let loaded = as_planned(&more, 0);
                            assert!(loaded.check(u64::MAX).is_err(), "{at}");
                        }
                    }
                    Pages::Floor => {
                        // Pages that fit hold fewer tokens than asked, and so the plan says.
                        assert!(floor.is_some(), "{at}");
                        let why = plan.check(u64::MAX).unwrap_err();
                        assert_eq!(why.code, Code::Config);
                        assert!(!why.why.contains("would fit"), "{at}: {}", why.why);
                    }
                    Pages::None | Pages::Context => panic!("{at}: no page at all"),
                }
            }
        }
        assert!(fitted >= 15, "{fitted}");
        // A card that the model alone fills: no page fits, and none is suggested.
        let full = Plan {
            ceiling: 30_000 << 20,
            ..target(3_888, 46_000)
        };
        assert_eq!(full.pages_that_fit(), Pages::None);
        let why = full.check(u64::MAX).unwrap_err();
        assert_eq!(why.code, Code::Config);
        assert!(why.why.ends_with("no --kv-pages fits"), "{}", why.why);
        let floor = Plan {
            min_capacity: Some(1),
            ..full
        };
        let why = floor.check(u64::MAX).unwrap_err();
        assert!(why.why.contains("at most 0 tokens"), "{}", why.why);
    }

    /// The plan of `a_plan_refuses_by_cause` that is over its ceiling by itself: the room on the
    /// card is there, and the ceiling is 100 MiB under what the plan holds at its peak.
    fn over_the_ceiling() -> Plan {
        let room = Plan {
            ceiling: 64 << 30,
            card: 64 << 30,
            ..target(3_888, 40_000)
        };
        Plan {
            ceiling: room.own_peak() - (100 << 20),
            ..room
        }
    }

    /// The start refuses pages that cannot hold one request of `--context` tokens before it looks at
    /// the plan (`room_for` in `main.rs`): such a page count is never suggested, whatever the
    /// ceiling lets through, and when none is left the refusal says so.
    #[test]
    fn pages_that_hold_less_than_the_context_are_not_suggested() {
        let over = over_the_ceiling();
        let Pages::Fit(most, tokens) = over.pages_that_fit() else {
            panic!("{:?}", over.pages_that_fit());
        };
        assert!(most < over.kv_pages && tokens < 743_953);
        let leading = "--mtp: this server would hold";
        let fit = format!("--kv-pages {most} would fit, with {tokens} tokens");
        let need = |context: usize| pages_for_context(&[over.block], context, PAGE as usize);
        // The context that the most pages hold exactly, and one token more.
        for context in [1, 2_048, 100_000, tokens - 1, tokens, tokens + 1, 262_144] {
            let plan = Plan {
                context,
                context_pages: need(context),
                ..over.clone()
            };
            let at = format!("context {context}, {} pages for it", plan.context_pages);
            let why = plan.check(4 << 30).unwrap_err();
            assert_eq!(why.code, Code::Config, "{at}: {}", why.why);
            assert!(why.why.starts_with(leading), "{at}: {}", why.why);
            match plan.pages_that_fit() {
                Pages::Fit(pages, held) => {
                    assert!(context <= tokens, "{at}");
                    assert_eq!((pages, held), (most, tokens), "{at}");
                    // A start with them holds a request of the whole context.
                    assert!(held >= context && pages >= plan.context_pages, "{at}");
                    assert!(why.why.contains(&fit), "{at}: {}", why.why);
                }
                Pages::Context => {
                    assert!(context > tokens, "{at}");
                    assert!(!why.why.contains("would fit"), "{at}: {}", why.why);
                    let none = format!(
                        "no --kv-pages fits one request of the {context} tokens of --context"
                    );
                    assert!(why.why.contains(&none), "{at}: {}", why.why);
                    assert!(why.why.contains("--sessions"), "{at}: {}", why.why);
                    assert!(why.why.contains("--card-ceiling-mib"), "{at}: {}", why.why);
                }
                other => panic!("{at}: {other:?}"),
            }
        }
        // By pages: the boundary is the most that fit, and one page more is over it.
        let at = |context_pages: usize| Plan {
            context_pages,
            ..over.clone()
        };
        assert_eq!(at(most).pages_that_fit(), Pages::Fit(most, tokens));
        assert_eq!(at(most + 1).pages_that_fit(), Pages::Context);
        assert_eq!(at(0).pages_that_fit(), Pages::Fit(most, tokens));
        // Where not even one page fits, a context of one page or none says that, as before.
        let full = Plan {
            ceiling: 30_000 << 20,
            ..target(3_888, 46_000)
        };
        assert_eq!(full.pages_that_fit(), Pages::None);
        assert_eq!(
            Plan {
                context_pages: 1,
                ..full.clone()
            }
            .pages_that_fit(),
            Pages::None
        );
        assert_eq!(
            Plan {
                context_pages: 2,
                ..full
            }
            .pages_that_fit(),
            Pages::Context
        );
    }

    /// The pages of a context are those that `KvLayout::pages` counts, which `Model::room` goes by:
    /// the same for arrays of one-token units, and for the others where the tokens fill their units.
    /// Never more, and under by a page for each such array at most.
    #[test]
    fn the_pages_of_a_context_are_those_of_the_layout() {
        use rllm_pool::{KvArray, KvLayout};
        let token = KvArray {
            unit_tokens: 1,
            unit_bytes: 1_000,
        };
        let group = KvArray {
            unit_tokens: 4,
            unit_bytes: 256,
        };
        let layer = [token, token, group, token];
        let arrays: Vec<KvArray> = layer.iter().cycle().take(12).copied().collect();
        let layout = KvLayout::new(arrays.clone(), 400_000, PAGE).unwrap();
        let blocks: Vec<usize> = (arrays.iter())
            .map(|a| (2_048 / a.unit_tokens * a.unit_bytes) as usize)
            .collect();
        let groups = arrays.iter().filter(|a| a.unit_tokens > 1).count();
        for context in [
            1, 2, 3, 4, 5, 2_048, 2_049, 262_144, 262_145, 333_333, 400_000,
        ] {
            let exact = layout.pages(context as u64);
            let said = pages_for_context(&blocks, context, PAGE as usize);
            let at = format!("context {context}: {said} of {exact}");
            assert!(said <= exact && exact - said <= groups, "{at}");
            if context % 4 == 0 {
                assert_eq!(said, exact, "{at}");
            }
        }
        // 125 pages of each array of tokens and 8 of the groups, as 262,144 tokens fill them; a
        // token more starts a page in each.
        assert_eq!(
            pages_for_context(&blocks, 262_144, PAGE as usize),
            9 * 125 + 3 * 8
        );
        assert_eq!(
            pages_for_context(&blocks, 262_145, PAGE as usize),
            9 * 126 + 3 * 9
        );
        // No arrays, no pages: nothing is asked of a plan that does not know them.
        assert_eq!(pages_for_context(&[], 262_144, PAGE as usize), 0);
    }
}
