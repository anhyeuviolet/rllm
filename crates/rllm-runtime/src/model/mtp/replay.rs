//! Judges the MTP layer against recorded answers of vLLM.
//!
//! Every block gets its recorded input, so that errors do not add up. The keys, values and index
//! keys of the attention are rllm's own, from the recorded inputs of the settled rows: with one
//! layer they depend on nothing else. Calls of more than four rows go through the kernels that
//! read prompts, the others through those of a decode step, as [`Mtp::read_step`] has it. Then
//! [`Mtp::read_chunk`] and [`Mtp::draft`] run on the recorded hidden rows and tokens, and their
//! predictions are counted against those of vLLM.
//!
//! The limits are those of `tolerance.json`, measured between two ways to compute the reference
//! and never on vLLM: its fused kernels may round elsewhere. A block beyond its limit is printed
//! as a FINDING and fails the run. It does not yet say who is wrong.
//!
//! That is up to the arbiter: with the answers of Transformers on the same inputs, see [`arbiter`],
//! these judge the experts, the final mixer and the selection. How far vLLM is from them is printed.
use super::*;
use crate::{
    attention::mtp_replay::{HostIndex, compare_groups, groups_apart},
    decoder::mtp_replay::{Fit, router_gap},
    replay::{BlockLimit, DiffMetrics, ToleranceFile, diff_bf16},
    replay_rows::sum_limit,
    summary::Summary,
};
use recording::{Call, Case, GROUPS, Reader, Values, best, last};
use rllm_checkpoint::fp8::bf16_to_f32;
use std::collections::BTreeMap;

mod arbiter;
pub(crate) mod cpu;
mod recording;
#[cfg(test)]
mod tests;

/// Tokens of whole groups that a row attends to at most.
const BUDGET: usize = 2048;
/// Picks of a row: the budget, then the open group.
const STRIDE: usize = BUDGET + 3;
/// Most rows that go through the kernels of a decode step.
const ROWS: usize = MTP_ROWS;
/// Predictions of step 1 that must agree where the recorded logits have no near tie.
const AGREEMENT: f64 = 0.95;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Block {
    Embedding,
    Fuse,
    MixAttention,
    Selection,
    Attention,
    MixExperts,
    Experts,
    Combine,
    Mixer,
    Head,
    Argmax,
}

impl Block {
    const ALL: [Self; 11] = [
        Self::Embedding,
        Self::Fuse,
        Self::MixAttention,
        Self::Selection,
        Self::Attention,
        Self::MixExperts,
        Self::Experts,
        Self::Combine,
        Self::Mixer,
        Self::Head,
        Self::Argmax,
    ];
    fn name(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Fuse => "fuse",
            Self::MixAttention => "mix_attention",
            Self::Selection => "selection",
            Self::Attention => "attention",
            Self::MixExperts => "mix_experts",
            Self::Experts => "experts",
            Self::Combine => "combine",
            Self::Mixer => "final_mixer",
            Self::Head => "lm_head",
            Self::Argmax => "argmax",
        }
    }
    /// Whether a call takes part.
    fn covers(self, call: &Call) -> bool {
        match self {
            Self::Selection => call.step == 1,
            Self::Mixer | Self::Head | Self::Argmax => call.sampled,
            _ => true,
        }
    }
    /// The kernels that a call takes here. The head only ever sees the sampled row.
    fn path(self, call: &Call) -> &'static str {
        match self {
            Self::Mixer | Self::Head | Self::Argmax => "rows",
            _ if call.settled > ROWS => "chunk",
            _ => "rows",
        }
    }
}

/// What the comparisons of a block and path add up to.
#[derive(Default)]
struct Tally {
    cases: usize,
    rows: usize,
    rel: (f64, String),
    peak: (f64, String),
    /// Comparisons beyond the limit.
    over: usize,
    /// Rows that would be beyond it by themselves. The limits were measured on whole calls, so
    /// this is only a hint where a call hides a row.
    alone: usize,
}

impl Tally {
    /// Adds a comparison of `rows` rows.
    fn count(&mut self, d: &DiffMetrics, rows: usize, over: bool, at: impl Fn() -> String) {
        self.cases += 1;
        self.rows += rows;
        self.over += usize::from(over);
        self.worst(d, at);
    }
    fn worst(&mut self, d: &DiffMetrics, at: impl Fn() -> String) {
        for (worst, value) in [(&mut self.rel, d.rel_l2), (&mut self.peak, d.peak)] {
            if worst.1.is_empty() || value > worst.0 {
                *worst = (value, at());
            }
        }
    }
    fn print(&self, what: &str) {
        println!(
            "{what}: cases={} rows={} beyond={} rel_l2={:.10} at {}, peak={:.10} at {} (printed only)",
            self.cases, self.rows, self.over, self.rel.0, self.rel.1, self.peak.0, self.peak.1
        );
    }
}

#[derive(Default)]
struct ExpertRows {
    /// Rows beyond their limit whose eighth and ninth router logits are a near tie, and that keep
    /// it with the scores that vLLM gave to these experts. The other rows beyond it are missed.
    ties: usize,
    /// Missed rows with such a near tie, which does not explain them.
    unexplained: usize,
    /// Rows with such a near tie at all, beyond the limit or not.
    near: usize,
    missed: usize,
}

#[derive(Default)]
struct SelectionRows {
    over_budget: usize,
    swapped: usize,
    /// Of these, rows whose swapped groups all score the same. A group that every head turns down
    /// scores 0, and which of those come first is up to the implementation.
    equal: usize,
}

/// How two selections of the same rows beyond the budget differ.
#[derive(Default)]
struct Apart {
    rows: usize,
    other: usize,
    /// Of the rows that differ, how far the farthest swapped group is from the cut as a share of
    /// the best score: by the scores of the reference, and by those without rounding to BF16.
    far: [Vec<f64>; 2],
}

/// The pairs of [`Apart`].
const PAIRS: [&str; 4] = [
    "rllm against the reference",
    "vLLM against the reference",
    "rllm against vLLM",
    "the reference in other pieces against itself",
];

/// Who is held to the answers of the arbiter beside rllm.
const BESIDE: [&str; 2] = ["vLLM", "the reference with the other products"];

/// What the arbiter's answers say beside the verdict.
#[derive(Default)]
struct Beside {
    apart: [Apart; 4],
    /// The rows of the experts by the rule for rllm but for its near ties.
    experts: [Tally; 2],
    /// Whole calls of the experts, as the limits were measured, without rllm's near ties: rllm,
    /// then [`BESIDE`].
    calls: [Tally; 3],
    /// The final mixer of [`BESIDE`].
    mixer: [Tally; 2],
}

/// rllm's attention in another format than BF16, on calls beyond the limit.
#[derive(Default)]
struct Rounding {
    calls: usize,
    /// Of these, calls in which rllm's two formats alone are that far apart.
    by_format: usize,
    /// All calls: this format against BF16, and BF16 against vLLM.
    own: Tally,
    bf16: Tally,
}

/// What the experts of a call should give.
struct Wanted<'a> {
    routed: &'a [u16],
    shared: &'a [u16],
    gate: &'a [u16],
    sum: &'a [u16],
}

/// Predictions of one step on the whole path.
#[derive(Default)]
struct Steps {
    rounds: usize,
    agree: usize,
    /// Rounds whose recorded logits have no near tie.
    clear: usize,
    clear_agree: usize,
    /// Rounds whose earlier predictions agreed, so that both sides read the same tokens.
    level: usize,
    level_agree: usize,
}

struct Bounds {
    by_block: BTreeMap<Block, BlockLimit>,
    experts: [BlockLimit; 2],
    /// [`ToleranceFile::router_logit_limit`].
    router: f64,
}

struct Judge {
    limits: Bounds,
    tallies: BTreeMap<(Block, &'static str), Tally>,
    findings: Vec<String>,
    experts: ExpertRows,
    selection: SelectionRows,
    near_argmax: usize,
    steps: [Steps; 3],
    /// The final mixer on the CPU, and how far it is from both sides: rllm from the way that
    /// rounds every operation, vLLM from the fused one, and those two from each other.
    mixer: cpu::Mixer,
    mixer_ways: [Tally; 3],
    beside: Beside,
    rounding: Rounding,
}

pub struct Options<'a> {
    pub format: &'static KvFormat,
    /// The only case to judge.
    pub case: Option<&'a str>,
    /// The answers of `tools/target/ref/mtp_arbiter.py`.
    pub arbiter: Option<&'a Path>,
    /// Where the attention outputs in BF16 go, or come from in another format.
    pub attention: Option<&'a Path>,
}

/// Loads the embedding, `lm_head` and the MTP layer, and judges the recording in `answers`.
pub fn replay(
    dir: &Path,
    manifest_dir: &Path,
    answers: &Path,
    tolerance: &Path,
    options: &Options<'_>,
    summary: &mut Summary,
) -> Result<()> {
    let tol: ToleranceFile = serde_json::from_slice(&std::fs::read(tolerance)?)?;
    let cases = recording::read(answers, options.case)?;
    // Before the weights, so that a missing limit fails at once.
    Bounds::read(&tol, options.format, &cases)?;
    if let Some(dir) = options.arbiter {
        arbiter::check(dir, &cases)?;
    }
    let end = cases.iter().map(Case::end).max().unwrap_or(0);
    let (mut model, mut mtp) = open(dir, manifest_dir, options.format, end + ROWS)?;
    let memory = |model: &Model<'_>, when: &str| -> Result<()> {
        let (free, total) = model.stream.context().mem_get_info()?;
        println!(
            "MEMORY {when}: {} MiB used on the card",
            (total - free) >> 20
        );
        Ok(())
    };
    memory(&model, "loaded")?;
    let judged = judge(&mut model, &mut mtp, cases, &tol, options, summary);
    memory(&model, "at the end")?;
    model.stream.context().check_err()?;
    match judged?.len() {
        0 => Ok(()),
        n => Err(RuntimeError::Verification(format!("{n} findings"))),
    }
}

/// The parts of the model that MTP uses: embedding, `lm_head` and the operators. The model comes
/// as a window of its first two layers, the smallest that the loader gives, and none of them runs.
fn open<'a>(
    dir: &'a Path,
    manifest_dir: &Path,
    format: &'static KvFormat,
    positions: usize,
) -> Result<(Model<'a>, Mtp)> {
    // The MTP layer reads chunks in the workspace of the model. Its state and KV stay unused.
    let limits = limits_for(1, PREFILL_CHUNK + 1);
    let mut model = Model::open(dir, manifest_dir, false, limits)?;
    let stream = model.stream.clone();
    model.accel = Some(ResidentAccel::new(stream.context())?);
    if *format != crate::kv_format::BF16 {
        // The kernels are compiled for a format and for the place of its scales.
        let beside = kv::beside(&Mtp::layout(&model, format, positions)?, format)?;
        let config = &model.manifest.config.text_config;
        model.attention = AttentionOps::with_kv(stream.clone(), config, format, beside)?;
    }
    let weights = MtpWeights::load(&Weights::mtp(dir, &model.manifest, &stream)?)?;
    // One session for the blocks and one for the whole path.
    let pages = 2 * Mtp::layout(&model, format, positions)?.pages(positions as u64);
    let mtp = Mtp::new(
        &model,
        weights,
        format,
        positions,
        2,
        pages,
        super::DraftHead::Bf16,
    )?;
    Ok((model, mtp))
}

impl Bounds {
    fn read(tol: &ToleranceFile, format: &KvFormat, cases: &[Case]) -> Result<Self> {
        let limit = |key: &str| -> Result<BlockLimit> {
            let block = tol.blocks.get(key).and_then(|b| b.limit.clone());
            block.ok_or_else(|| invalid(format!("tolerance.json has no limit for {key}")))
        };
        let mut attention = limit("self_attn.out")?;
        if let Some([rel_l2, max_abs_over_max_ref]) = format.out_limit {
            // The limit of this format, which `replay_attention` holds it to.
            attention = BlockLimit {
                rel_l2,
                max_abs_over_max_ref,
            };
        } else if *format != crate::kv_format::BF16 {
            // As `replay_attention`: without an approved limit the output is measured and not judged.
            println!("KV {format} has no approved limit: the attention is printed only");
            attention = BlockLimit {
                rel_l2: f64::INFINITY,
                max_abs_over_max_ref: f64::INFINITY,
            };
        }
        let mixed = limit("hyper_connection.mixed")?;
        let mut by_block = BTreeMap::from([
            (Block::Attention, attention),
            (Block::MixAttention, mixed.clone()),
            (Block::MixExperts, mixed.clone()),
            (Block::Combine, mixed),
            (Block::Mixer, limit("final_mixer.out")?),
            (Block::Head, limit("lm_head.out")?),
        ]);
        // Up to the budget there is nothing to choose.
        if cases.iter().any(|c| c.end() > BUDGET) {
            by_block.insert(Block::Selection, limit("self_attn.selection")?);
        }
        Ok(Self {
            by_block,
            experts: [limit("experts.out")?, limit("shared_expert.out")?],
            router: tol
                .router_logit_limit
                .ok_or_else(|| invalid("tolerance.json has no router_logit_limit"))?,
        })
    }
}

fn beyond(d: &DiffMetrics, limit: &BlockLimit) -> bool {
    d.rel_l2 > limit.rel_l2 || d.peak > limit.max_abs_over_max_ref
}

/// The limit of the fusion, by the rule of `tolerance.json`: twice the largest difference of two
/// valid ways to compute it, here BF16 rounding after every operation and f32 rounded once.
/// Both on the CPU and on the recorded inputs, before the card computes anything.
fn fuse_limit(model: &Model<'_>, mtp: &Mtp, cases: &[Case]) -> Result<BlockLimit> {
    let host =
        |w: &Weight<u16>| -> Result<Vec<f32>> { Ok(cpu::widen(&model.stream.clone_dtoh(&**w)?)) };
    let [e, h] = &mtp.weights.norms;
    let [fe, fh] = &mtp.weights.fc;
    let fuse = cpu::Fuse {
        norms: [host(e)?, host(h)?],
        fc: [host(fe)?, host(fh)?],
        hidden: H,
        eps: model.eps,
    };
    let mut two_ways = Tally::default();
    let mut recorded = [Tally::default(), Tally::default()];
    for call in cases.iter().flat_map(Case::calls) {
        let mut file = Reader::open(call)?;
        let (embedding, hidden) = (file.bf16("embedding")?, file.bf16("hidden_states")?);
        let sum = recorded_sum(&file.bf16("fc_embedding")?, &file.bf16("fc_hidden")?);
        let stepwise = fuse.stepwise(&embedding, &hidden);
        let once = fuse.once(&embedding, &hidden);
        two_ways.cases += 1;
        two_ways.worst(&diff_bf16(&once, &stepwise)?, || call.name());
        for (tally, way) in recorded.iter_mut().zip([&stepwise, &once]) {
            tally.worst(&diff_bf16(way, &sum)?, || call.name());
        }
    }
    let limit = BlockLimit {
        rel_l2: 2. * two_ways.rel.0,
        max_abs_over_max_ref: 2. * two_ways.peak.0,
    };
    println!(
        "FUSE_LIMIT rel_l2={:.10} peak={:.10}: twice the largest difference of two ways on the CPU \
         over {} calls (rel_l2 at {}, peak at {})",
        limit.rel_l2, limit.max_abs_over_max_ref, two_ways.cases, two_ways.rel.1, two_ways.peak.1
    );
    for (way, tally) in ["BF16 after every operation", "f32 rounded once"]
        .iter()
        .zip(&recorded)
    {
        println!(
            "FUSE_CPU {way} against vLLM: rel_l2={:.10} at {}, peak={:.10} at {} (printed only)",
            tally.rel.0, tally.rel.1, tally.peak.0, tally.peak.1
        );
    }
    Ok(limit)
}

fn final_mixer(model: &Model<'_>, mtp: &Mtp) -> Result<cpu::Mixer> {
    let host =
        |w: &Weight<u16>| -> Result<Vec<f32>> { Ok(cpu::widen(&model.stream.clone_dtoh(&**w)?)) };
    let [norm, down, up] = &mtp.weights.mixer;
    Ok(cpu::Mixer {
        norm: host(norm)?,
        down: host(down)?,
        up: host(up)?,
        inject: Vec::new(),
        hidden: H,
        eps: model.eps,
    })
}

/// `fc_hidden + fc_embedding` on every branch, in f32, then rounded to BF16.
fn recorded_sum(embedding: &[u16], hidden: &[u16]) -> Vec<u16> {
    cpu::fused(&cpu::widen(embedding), &cpu::widen(hidden), H)
}

/// Returns what does not hold.
fn judge(
    model: &mut Model<'_>,
    mtp: &mut Mtp,
    cases: Vec<Case>,
    tol: &ToleranceFile,
    options: &Options<'_>,
    summary: &mut Summary,
) -> Result<Vec<String>> {
    let mut limits = Bounds::read(tol, options.format, &cases)?;
    let fuse = fuse_limit(model, mtp, &cases)?;
    limits.by_block.insert(Block::Fuse, fuse);
    if model.attention.budget() != BUDGET {
        return Err(invalid("expected a budget of 2,048 tokens"));
    }
    let mut index = HostIndex::new(&model.attention, &mtp.weights.attention)?;
    let mut judge = Judge {
        limits,
        tallies: BTreeMap::new(),
        findings: Vec::new(),
        experts: ExpertRows::default(),
        selection: SelectionRows::default(),
        near_argmax: 0,
        steps: Default::default(),
        mixer: final_mixer(model, mtp)?,
        mixer_ways: Default::default(),
        beside: Beside::default(),
        rounding: Rounding::default(),
    };
    for case in &cases {
        let before = judge.findings.len();
        // One broken case must not hide the others.
        if let Err(e) = judge.case(model, mtp, &mut index, case, options) {
            judge.finding(format!("{}: {e}", case.name));
        }
        println!(
            "CASE {} calls={} rounds={} findings={}",
            case.name,
            case.calls().count(),
            case.rounds.len(),
            judge.findings.len() - before
        );
    }
    Ok(judge.close(&cases, options, summary))
}

// The blocks of `Mtp`, each on an input of its own: more than `ROWS` rows with the kernels that
// `Mtp::chunk` launches, others with those of `Mtp::rows`.

/// The mix before the attention: what the attention reads, and the weights of its injection.
fn mix_attention(
    model: &mut Model<'_>,
    mtp: &Mtp,
    x: &CudaSlice<u16>,
) -> Result<crate::decoder::HyperOutput> {
    let (weights, aux) = (&mtp.weights.layer.attn, aux(&mut model.accel)?);
    if x.len() <= ROWS * WIDTH {
        model.decoder.hyper_rows(x, weights, aux)
    } else {
        model.decoder.hyper_with_aux(x, weights, Some(aux))
    }
}

/// Adds the attention to its residual `x`, and mixes for the experts.
fn mix_experts(
    model: &mut Model<'_>,
    mtp: &Mtp,
    x: &mut CudaSlice<u16>,
    attention: &CudaSlice<u16>,
    injection: &CudaSlice<u16>,
) -> Result<crate::decoder::HyperPrequantOutput> {
    let (weights, aux) = (&mtp.weights.layer.mlp, aux(&mut model.accel)?);
    let ops = &mut model.decoder;
    if x.len() <= ROWS * WIDTH {
        ops.residual_and_hyper_prequant_rows(x, attention, injection, weights, aux)
    } else {
        ops.residual_and_hyper_prequant_with_aux(x, attention, injection, weights, Some(aux))
    }
}

/// The output of the experts, and the logits of their router.
fn experts(model: &mut Model<'_>, mtp: &Mtp, x: &CudaSlice<u16>) -> Result<(Vec<u16>, Vec<u16>)> {
    let (layer, aux) = (&mtp.weights.layer, aux(&mut model.accel)?);
    let ops = &mut model.decoder;
    let x = ops.prequantized(x)?;
    let (out, routing) = if x.mixed.len() <= ROWS * H {
        let out = ops.sparse_moe_rows(&x, layer, aux)?;
        (out, ops.route_rows(&x.mixed, layer)?)
    } else {
        let (fp8, scales) = (&x.x_fp8, &x.act_scales);
        let out =
            ops.sparse_moe_output_prequant_with_aux(&x.mixed, fp8, scales, layer, Some(aux))?;
        (out, ops.router(&x.mixed, layer)?)
    };
    let stream = &model.stream;
    Ok((
        stream.clone_dtoh(&*out)?,
        stream.clone_dtoh(&*routing.logits)?,
    ))
}

/// What the routed output `of` someone else is made of, for the reader of a finding.
fn fitted(fit: &Fit, of: &str) -> String {
    let scores = fit
        .scores
        .iter()
        .filter(|s| s.1.abs() > 0.002 || s.2 > 0.002);
    let scores: Vec<_> = scores
        .map(|(id, theirs, ours)| format!("{id}:{theirs:.4}/{ours:.4}"))
        .collect();
    format!(
        "experts:scores of {of}/rllm {}, rel_l2={:.8} left over",
        scores.join(" "),
        fit.rest.rel_l2
    )
}

/// Where steps 2 and 3 of a round find the selection of step 1.
struct Selected {
    /// Position of the sampled row.
    at: usize,
    /// Its row among the picks of the session.
    row: usize,
}

/// The attention of a call. A call of step 1 selects, writes the keys and values of its rows for
/// good, and returns its picks. A later one reads the selection of step 1.
fn attention(
    model: &mut Model<'_>,
    mtp: &Mtp,
    session: &mut MtpSession,
    call: &Call,
    x: &CudaSlice<u16>,
    selected: &mut Selected,
) -> Result<(Vec<u16>, Vec<i32>)> {
    let (n, past) = (call.settled, call.past);
    let stream = model.stream.clone();
    if call.step > 1 {
        let seen = Some((selected.at, selected.row));
        let out = mtp.attention(model, session, Place { past, seen }, x)?;
        return Ok((stream.clone_dtoh(&*out)?, Vec::new()));
    }
    selected.at = past + n - 1;
    if n <= ROWS {
        let out = mtp.attention(model, session, Place { past, seen: None }, x)?;
        session.cache.past = past + n;
        selected.row = n - 1;
        let picks = stream.clone_dtoh(&session.picks.slice(..n * STRIDE))?;
        return Ok((stream.clone_dtoh(&*out)?, picks));
    }
    session.pages.grow(past + n)?;
    let (cos, sin) = rotary(past, n, model.attention.theta);
    let (cos, sin) = (stream.clone_htod(&cos)?, stream.clone_htod(&sin)?);
    let rope = RopeViews {
        cos: cos.slice(..),
        sin: sin.slice(..),
        past,
        len: n,
    };
    let (w, cache) = (&mtp.weights.attention, &mut session.cache);
    let aux = aux(&mut model.accel)?;
    let ops = &mut model.attention;
    let (out, picks) = ops.qsa_with_rope_views(x, w, cache, &rope, Some(aux))?;
    // The steps after a prompt read the selection of its last row. `Mtp::draft` reads that row
    // by itself, which leaves its picks at the same place.
    selected.row = 0;
    stream.memcpy_dtod(
        &picks.slice((n - 1) * STRIDE..),
        &mut session.picks.slice_mut(..STRIDE),
    )?;
    Ok((stream.clone_dtoh(&*out)?, stream.clone_dtoh(&*picks)?))
}

impl Judge {
    fn finding(&mut self, text: String) {
        println!("FINDING {text}");
        self.findings.push(text);
    }

    fn tally(&mut self, block: Block, call: &Call) -> &mut Tally {
        self.tallies.entry((block, block.path(call))).or_default()
    }

    /// Holds the rows of a call to the limit of `block` as one, as the limits were measured.
    fn hold(&mut self, block: Block, call: &Call, got: &[u16], want: &[u16]) {
        let limit = self.limits.by_block[&block].clone();
        let width = if matches!(block, Block::Mixer | Block::Head) {
            want.len()
        } else {
            want.len() / call.settled
        };
        // A block of the sampled row alone has the position of that row.
        let first = call.past + call.settled - want.len() / width;
        let place = |row: usize| {
            let row = first - call.past + row;
            format!("{} row {row} at position {}", call.name(), call.past + row)
        };
        let whole = diff_bf16(got, want);
        let tally = self.tally(block, call);
        tally.cases += 1;
        tally.rows += want.len() / width;
        let whole = match whole {
            Ok(whole) => whole,
            Err(e) => {
                tally.over += 1;
                let (name, path) = (block.name(), block.path(call));
                return self.finding(format!("{name} ({path}): {}: {e}", call.name()));
            }
        };
        let (mut worst, mut far) = (0, None::<DiffMetrics>);
        for (i, (got, want)) in got.chunks(width).zip(want.chunks(width)).enumerate() {
            let Ok(d) = diff_bf16(got, want) else {
                continue;
            };
            tally.alone += usize::from(beyond(&d, &limit));
            if far.is_none_or(|far| d.rel_l2 > far.rel_l2) {
                (worst, far) = (i, Some(d));
            }
        }
        tally.worst(&whole, || place(worst));
        if beyond(&whole, &limit) {
            tally.over += 1;
            let row = far.unwrap_or(whole);
            self.finding(format!(
                "{} ({}): {}: the call has rel_l2={:.8} peak={:.8}, that row alone {:.8} and {:.8}, \
                 limit {:.8} and {:.8}, farthest value {} off with a largest of {}",
                block.name(),
                block.path(call),
                place(worst),
                whole.rel_l2,
                whole.peak,
                row.rel_l2,
                row.peak,
                limit.rel_l2,
                limit.max_abs_over_max_ref,
                whole.max_abs,
                whole.max_ref
            ));
        }
    }

    fn case(
        &mut self,
        model: &mut Model<'_>,
        mtp: &mut Mtp,
        index: &mut HostIndex,
        case: &Case,
        options: &Options<'_>,
    ) -> Result<()> {
        let capacity = case.end() + ROWS;
        let mut blocks = mtp.session(model, capacity)?;
        let mut path = mtp.session(model, capacity)?;
        let mut selected = Selected { at: 0, row: 0 };
        // The recorded inputs of the attention at every settled position.
        let mut history = Vec::new();
        index.rewind(0);
        for call in &case.chunks {
            let values = Reader::open(call)?.values()?;
            let place = (&mut blocks, &mut selected);
            let from = (call, &values, options);
            self.call(model, mtp, place, (index, &mut history), from)?;
            let hidden = model.stream.clone_htod(&values.hidden)?;
            mtp.read_chunk(model, &mut path, &call.ids, &hidden, call.past)?;
        }
        for (i, round) in case.rounds.iter().enumerate() {
            let mut seen: Vec<Values> = Vec::new();
            for call in round {
                let values = Reader::open(call)?.values()?;
                if let (Some(before), Some(first)) = (seen.last(), seen.first()) {
                    recording::chained((call, &values), before, (&round[0], first))?;
                }
                let place = (&mut blocks, &mut selected);
                let from = (call, &values, options);
                self.call(model, mtp, place, (index, &mut history), from)?;
                seen.push(values);
            }
            // What vLLM predicted. It read the first two itself. The third one comes back in the
            // next window if it was accepted.
            let third = case
                .rounds
                .get(i + 1)
                .filter(|next| next[0].settled == ROWS);
            let next = [
                Some(round[1].ids[0]),
                Some(round[2].ids[0]),
                third.map(|next| next[0].ids[2]),
            ];
            for ((call, values), next) in round.iter().zip(&seen).zip(next) {
                self.argmax(model, call, values, next)?;
            }
            self.predict(model, mtp, &mut path, round, &seen)?;
        }
        Ok(())
    }

    /// The blocks of one call, each on its recorded input.
    fn call(
        &mut self,
        model: &mut Model<'_>,
        mtp: &mut Mtp,
        (session, selected): (&mut MtpSession, &mut Selected),
        (index, history): (&mut HostIndex, &mut Vec<u16>),
        (call, v, options): (&Call, &Values, &Options<'_>),
    ) -> Result<()> {
        let answer = options.arbiter.map(|dir| arbiter::read(dir, call, v));
        let answer = answer.transpose()?;
        let stream = model.stream.clone();
        let up = |x: &[u16]| stream.clone_htod(x);

        let ids = stream.clone_htod(&call.ids)?;
        let n = call.settled;
        let got = model
            .text
            .embedding_device_ids(&model.embed, ids.slice(..), n, H)?;
        let same = stream.clone_dtoh(&*got)? == v.embedding;
        let tally = self.tally(Block::Embedding, call);
        (tally.cases, tally.rows) = (tally.cases + 1, tally.rows + n);
        if !same {
            tally.over += 1;
            self.finding(format!("embedding: {}: other bits", call.name()));
        }

        let sum = recorded_sum(&v.fc_embedding, &v.fc_hidden);
        let got = mtp.fuse(model, &call.ids, &up(&v.hidden)?, n <= ROWS, &[])?;
        self.hold(Block::Fuse, call, &stream.clone_dtoh(&*got)?, &sum);

        let mut x = up(&sum)?;
        let mix = mix_attention(model, mtp, &x)?;
        self.hold(
            Block::MixAttention,
            call,
            &stream.clone_dtoh(&*mix.mixed)?,
            &v.attn_in,
        );

        let attn_in = up(&v.attn_in)?;
        let (got, picks) = attention(model, mtp, session, call, &attn_in, selected)?;
        let before = (self.selection.swapped, self.findings.len());
        if call.step == 1 {
            history.extend_from_slice(&v.attn_in);
            let selection = answer.as_ref().and_then(|a| a.selection.as_ref());
            self.selection(index, history, call, (&picks, &v.groups), selection)?;
        }
        let swapped = self.selection.swapped - before.0;
        self.hold(Block::Attention, call, &got, &v.attn_out);
        if let Some(dir) = options.attention {
            self.rounding(dir, options.format, call, &got, &v.attn_out)?;
        }
        if swapped > 0 && self.findings.len() > before.1 {
            println!(
                "NOTE {}: {swapped} of its rows chose other groups",
                call.name()
            );
        }

        let attn_out = up(&v.attn_out)?;
        let mix = mix_experts(model, mtp, &mut x, &attn_out, &mix.injection)?;
        self.hold(
            Block::MixExperts,
            call,
            &stream.clone_dtoh(&*mix.mixed)?,
            &v.mlp_in,
        );

        let merged = cpu::merged(&v.routed, &v.shared, &v.gate, H);
        let wanted = match &answer {
            Some(a) => Wanted {
                routed: &a.routed,
                shared: &a.shared,
                gate: &a.gate,
                sum: &a.merged,
            },
            None => Wanted {
                routed: &v.routed,
                shared: &v.shared,
                gate: &v.gate,
                sum: &merged,
            },
        };
        let beside = answer.as_ref().map(|a| [&merged[..], &a.merged_other[..]]);
        self.experts(model, mtp, call, &v.mlp_in, wanted, beside)?;

        let experts = up(&merged)?;
        let ops = &model.decoder;
        ops.residual_in_place(&mut x, &experts, &mix.injection)?;
        self.hold(Block::Combine, call, &stream.clone_dtoh(&x)?, &v.multi_out);

        if call.sampled {
            let row = last(&v.multi_out, WIDTH);
            let (got, _) = mtp.head(model, &up(row)?)?;
            let (got, want) = (stream.clone_dtoh(&*got)?, last(&v.single_out, H));
            match &answer {
                None => self.hold(Block::Mixer, call, &got, want),
                Some(a) => {
                    self.hold(Block::Mixer, call, &got, &a.single_out);
                    let sides = [want, &a.single_out_other];
                    for (tally, x) in self.beside.mixer.iter_mut().zip(sides) {
                        let d = diff_bf16(x, &a.single_out)?;
                        let over = beyond(&d, &self.limits.by_block[&Block::Mixer]);
                        tally.count(&d, 1, over, || call.name());
                    }
                }
            }
            let (stepwise, fused) = (self.mixer.mix(row, false).0, self.mixer.mix(row, true).0);
            let pairs = [
                (&got[..], &stepwise[..]),
                (want, &fused[..]),
                (&stepwise[..], &fused[..]),
            ];
            for (tally, (a, b)) in self.mixer_ways.iter_mut().zip(pairs) {
                tally.worst(&diff_bf16(a, b)?, || call.name());
            }
        }
        Ok(())
    }

    /// Holds the picks of a call of step 1 to the recorded groups, or beyond the budget to those
    /// of the reference if there are any.
    fn selection(
        &mut self,
        index: &mut HostIndex,
        history: &[u16],
        call: &Call,
        (picks, groups): (&[i32], &[i32]),
        reference: Option<&arbiter::Selection>,
    ) -> Result<()> {
        let limit = self.limits.by_block.get(&Block::Selection).cloned();
        let tally = self.tally(Block::Selection, call);
        tally.cases += 1;
        tally.rows += call.settled;
        let picks = picks.as_chunks::<STRIDE>().0.iter();
        let groups = groups.as_chunks::<GROUPS>().0;
        for (row, (picks, groups)) in picks.zip(groups).enumerate() {
            let at = call.past + row;
            self.selection.over_budget += usize::from((at + 1) / 4 > BUDGET / 4);
            let reference = reference.and_then(|r| r.row(row, at));
            if let Some(r) = &reference {
                // The first token of every whole group.
                let whole = ((at + 1) / 4 * 4) as i32;
                let first = picks
                    .iter()
                    .filter(|&&p| (0..whole).contains(&p) && p % 4 == 0);
                let own: Vec<i32> = first.map(|p| p / 4).collect();
                let pairs = [
                    (&own[..], r.groups),
                    (groups, r.groups),
                    (&own, groups),
                    (r.in_pieces, r.groups),
                ];
                for (total, (a, b)) in self.beside.apart.iter_mut().zip(pairs) {
                    total.rows += 1;
                    if let Some(far) = groups_apart(a, b, at, BUDGET, r.scores)? {
                        total.other += 1;
                        total.far[0].push(far);
                        let exact = groups_apart(a, b, at, BUDGET, r.exact)?;
                        total.far[1].extend(exact);
                    }
                }
            }
            let groups = reference.as_ref().map_or(&groups[..], |r| r.groups);
            let scores = || match &reference {
                Some(r) => r.scores.to_vec(),
                None => index.scores(history, at),
            };
            let place = format!("{} row {row} at position {at}", call.name());
            let path = Block::Selection.path(call);
            let why = match compare_groups(picks, groups, at, BUDGET, scores) {
                Ok(None) => continue,
                Ok(Some(far)) => {
                    self.selection.swapped += 1;
                    self.selection.equal += usize::from(far == 0.);
                    let tally = self.tally(Block::Selection, call);
                    if far > tally.peak.0 {
                        tally.peak = (far, place.clone());
                    }
                    let most = limit.as_ref().map_or(0., |l| l.max_abs_over_max_ref);
                    if far <= most {
                        continue;
                    }
                    format!(
                        "a swapped group is {far:.8} of the best score from the cut, limit {most:.8}"
                    )
                }
                Err(e) => e.to_string(),
            };
            self.tally(Block::Selection, call).over += 1;
            self.finding(format!("selection ({path}): {place}: {why}"));
        }
        Ok(())
    }

    /// Keeps the attention outputs of a run in BF16 in `dir`. A run in another format prints beside
    /// a call beyond its limit how much of that its own rounding of the keys and values makes up.
    fn rounding(
        &mut self,
        dir: &Path,
        format: &KvFormat,
        call: &Call,
        got: &[u16],
        want: &[u16],
    ) -> Result<()> {
        let path = dir.join(&call.case).join(format!("{:05}.bf16", call.n));
        if *format == crate::kv_format::BF16 {
            std::fs::create_dir_all(dir.join(&call.case))?;
            let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
            return Ok(std::fs::write(path, bytes)?);
        }
        let bytes = std::fs::read(&path)
            .map_err(|e| invalid(format!("{}: {e}, run --kv bf16 first", path.display())))?;
        let words = bytes.as_chunks().0.iter();
        let bf16: Vec<u16> = words.map(|&c| u16::from_le_bytes(c)).collect();
        let limit = &self.limits.by_block[&Block::Attention];
        let whole = diff_bf16(got, want)?;
        let (own, theirs) = (diff_bf16(got, &bf16)?, diff_bf16(&bf16, want)?);
        let n = call.settled;
        let name = || call.name();
        let far = beyond(&own, limit);
        self.rounding.own.count(&own, n, far, name);
        let also = beyond(&theirs, limit);
        self.rounding.bf16.count(&theirs, n, also, name);
        if beyond(&whole, limit) {
            self.rounding.calls += 1;
            self.rounding.by_format += usize::from(far);
            println!(
                "ROUNDING {} rows={n}: {format} against vLLM {:.8} and {:.8}, against rllm in BF16 \
                 {:.8} and {:.8}, rllm in BF16 against vLLM {:.8} and {:.8}",
                call.name(),
                whole.rel_l2,
                whole.peak,
                own.rel_l2,
                own.peak,
                theirs.rel_l2,
                theirs.peak
            );
        }
        Ok(())
    }

    /// The experts, row by row. The sum of the routed and the shared expert may be off by what the
    /// limits of both allow. A row beyond that is a tie if the router could as well have taken
    /// the ninth expert and that is what vLLM did, and missed if not. With the arbiter `v` is what
    /// it says in place of vLLM, and `beside` are other sums, which are only counted.
    fn experts(
        &mut self,
        model: &mut Model<'_>,
        mtp: &mut Mtp,
        call: &Call,
        mlp_in: &[u16],
        v: Wanted<'_>,
        beside: Option<[&[u16]; 2]>,
    ) -> Result<()> {
        let (got, logits) = experts(model, mtp, &model.stream.clone_htod(mlp_in)?)?;
        let want = v.sum;
        let name = if beside.is_some() {
            "the reference"
        } else {
            "vLLM"
        };
        let mut ties = Vec::new();
        let (router, limits) = (self.limits.router, self.limits.experts.clone());
        let value = |&v: &u16| f64::from(bf16_to_f32(v));
        let tally = self.tally(Block::Experts, call);
        tally.cases += 1;
        tally.rows += call.settled;
        for row in 0..call.settled {
            let of = |x: &[u16]| -> Vec<f64> { x[row * H..][..H].iter().map(value).collect() };
            let open = 1. / (1. + (-value(&v.gate[row])).exp());
            let shared = of(v.shared).iter().map(|s| open * s).collect();
            let limit = sum_limit(&limits, &[of(v.routed), shared], &of(want));
            let place = format!("{} row {row} at position {}", call.name(), call.past + row);
            let gap = router_gap(&logits[row * 256..][..256]);
            self.experts.near += usize::from(gap <= router);
            for (tally, x) in self.beside.experts.iter_mut().zip(beside.iter().flatten()) {
                let d = diff_bf16(&x[row * H..][..H], &want[row * H..][..H])?;
                tally.count(&d, 1, beyond(&d, &limit), || place.clone());
            }
            let d = diff_bf16(&got[row * H..][..H], &want[row * H..][..H]);
            let why = match d {
                Ok(d) if !beyond(&d, &limit) => {
                    self.tally(Block::Experts, call).worst(&d, || place.clone());
                    continue;
                }
                Ok(d) => {
                    let fit = model.decoder.fit_experts(
                        &mlp_in[row * H..][..H],
                        &logits[row * 256..][..256],
                        &v.routed[row * H..][..H],
                        router,
                        &mtp.weights.layer,
                    )?;
                    // rllm's row with the scores of vLLM: what else differs stays different.
                    let ours = got[row * H..][..H].iter().map(value).zip(&fit.change);
                    let ours: Vec<f32> = ours.map(|(v, c)| (v + c) as f32).collect();
                    let left = diff_bf16(&cpu::narrow(&ours), &want[row * H..][..H])?;
                    let explained = !beyond(&left, &limit);
                    let what = format!(
                        "rel_l2={:.8} peak={:.8}, limit {:.8} and {:.8}, router gap {gap}, {}",
                        d.rel_l2,
                        d.peak,
                        limit.rel_l2,
                        limit.max_abs_over_max_ref,
                        fitted(&fit, name)
                    );
                    if gap <= router && explained {
                        self.experts.ties += 1;
                        ties.push(row);
                        println!("TIE {place}: {what}");
                        continue;
                    }
                    self.experts.unexplained += usize::from(gap <= router);
                    let left = format!("{:.8} and {:.8}", left.rel_l2, left.peak);
                    format!("{what}. With the scores of {name} rllm is {left} off")
                }
                Err(e) => e.to_string(),
            };
            self.experts.missed += 1;
            self.tally(Block::Experts, call).over += 1;
            let path = Block::Experts.path(call);
            self.finding(format!("experts ({path}): MISSED {place}: {why}"));
        }
        let Some([vllm, other]) = beside else {
            return Ok(());
        };
        // The call as one, as the limits were measured.
        let kept: Vec<usize> = (0..call.settled).filter(|r| !ties.contains(r)).collect();
        if kept.is_empty() {
            return Ok(());
        }
        let rows = |x: &[u16]| -> Vec<u16> {
            let rows = kept.iter().flat_map(|row| &x[row * H..][..H]);
            rows.copied().collect()
        };
        let wide = |x: &[u16]| -> Vec<f64> { x.iter().map(value).collect() };
        let shared = kept.iter().flat_map(|&row| {
            let open = 1. / (1. + (-value(&v.gate[row])).exp());
            v.shared[row * H..][..H]
                .iter()
                .map(move |s| open * value(s))
        });
        let parts = [wide(&rows(v.routed)), shared.collect()];
        let want = rows(want);
        let limit = sum_limit(&limits, &parts, &wide(&want));
        for (tally, x) in self.beside.calls.iter_mut().zip([&got[..], vllm, other]) {
            let d = diff_bf16(&rows(x), &want)?;
            tally.count(&d, kept.len(), beyond(&d, &limit), || call.name());
        }
        Ok(())
    }

    /// A gap of the best two logits that `lm_head.out` alone may close: each of them may be off
    /// by the limit.
    fn tiny(&self, logits: &[u16]) -> f32 {
        let largest = logits
            .iter()
            .map(|&v| bf16_to_f32(v).abs())
            .fold(0., f32::max);
        2. * self.limits.by_block[&Block::Head].max_abs_over_max_ref as f32 * largest
    }

    /// `lm_head` on the recorded row, and the token it gives. `next` is the one that vLLM went on
    /// with, where the recording shows it.
    fn argmax(
        &mut self,
        model: &mut Model<'_>,
        call: &Call,
        v: &Values,
        next: Option<u32>,
    ) -> Result<()> {
        let row = model.stream.clone_htod(last(&v.single_out, H))?;
        let head = Head::of(&model.head)?;
        let mut got = workspace::uninit::<u16>(&model.stream, v.logits.len())?;
        let ops = &mut model.text;
        ops.lm_head_rows(&row, &head.lm_head, H, got.write())?;
        let got = model.stream.clone_dtoh(&*got)?;
        self.hold(Block::Head, call, &got, &v.logits);

        let (top, _, ids) = best(&v.logits);
        let tiny = self.tiny(&v.logits);
        // Of equal logits rllm takes the lowest id.
        let (_, _, ours) = best(&got);
        let tally = self.tally(Block::Argmax, call);
        (tally.cases, tally.rows) = (tally.cases + 1, tally.rows + 1);
        let want = next.unwrap_or(ids[0]);
        let why = if !ids.contains(&want) {
            format!("vLLM went on with {want}, its logits say {ids:?}")
        } else if ours[0] == want {
            return Ok(());
        } else {
            let behind = top - bf16_to_f32(v.logits[ours[0] as usize]);
            if behind <= tiny {
                self.near_argmax += 1;
                return Ok(());
            }
            format!("rllm takes {}, vLLM {want}, {behind} ahead", ours[0])
        };
        self.tally(Block::Argmax, call).over += 1;
        self.finding(format!("argmax: {}: {why}", call.name()));
        Ok(())
    }

    /// The whole path of a round as it will run: the prompt but for its last row through
    /// `read_chunk`, the rest through `draft`.
    fn predict(
        &mut self,
        model: &mut Model<'_>,
        mtp: &mut Mtp,
        session: &mut MtpSession,
        round: &recording::Round,
        seen: &[Values],
    ) -> Result<()> {
        let (call, v) = (&round[0], &seen[0]);
        let read = if call.settled > ROWS {
            call.settled - 1
        } else {
            0
        };
        if read > 0 {
            let hidden = model.stream.clone_htod(&v.hidden[..read * WIDTH])?;
            mtp.read_chunk(model, session, &call.ids[..read], &hidden, call.past)?;
        }
        let hidden = model.stream.clone_htod(&v.hidden[read * WIDTH..])?;
        let mut feeds = [MtpFeed {
            session,
            tokens: &call.ids[read..],
            hidden: &hidden,
        }];
        let ours = mtp.draft(model, &mut feeds, 3)?.remove(0);
        if ours.len() != 3 {
            return Err(invalid("draft returned another number of tokens"));
        }
        let mut level = true;
        for (i, &ours) in ours.iter().enumerate() {
            let (_, gap, ids) = best(&seen[i].logits);
            // The recorded token of steps 1 and 2 is the next input. `argmax` holds it to `ids`.
            let theirs = round.get(i + 1).map_or(ids[0], |next| next.ids[0]);
            let agree = ours == theirs || (i == 2 && ids.contains(&ours));
            let clear = gap > self.tiny(&seen[i].logits);
            let steps = &mut self.steps[i];
            steps.rounds += 1;
            steps.agree += usize::from(agree);
            steps.clear += usize::from(clear);
            steps.clear_agree += usize::from(clear && agree);
            steps.level += usize::from(level);
            steps.level_agree += usize::from(level && agree);
            if !agree {
                println!(
                    "PATH {} step {}: rllm {ours}, vLLM {theirs}, gap {gap}{}{}",
                    round[i].name(),
                    i + 1,
                    if clear { "" } else { " (tiny)" },
                    if level { "" } else { ", after another token" }
                );
            }
            level &= agree;
        }
        Ok(())
    }

    /// Prints what was compared, and gives the verdict.
    fn close(
        mut self,
        cases: &[Case],
        options: &Options<'_>,
        summary: &mut Summary,
    ) -> Vec<String> {
        // What the recording asks for, counted apart from what was compared.
        for block in Block::ALL {
            let mut paths = BTreeMap::from([("rows", 0)]);
            if block < Block::Mixer {
                paths.insert("chunk", 0);
            }
            for call in cases.iter().flat_map(Case::calls) {
                *paths.entry(block.path(call)).or_default() += usize::from(block.covers(call));
            }
            for (path, wanted) in paths {
                let tally = self.tallies.entry((block, path)).or_default();
                let cases = tally.cases;
                let limit = self.limits.by_block.get(&block);
                let limit = match (block, limit) {
                    (Block::Embedding, _) => "exact".into(),
                    (Block::Experts, _) => "by row from experts.out and shared_expert.out".into(),
                    (Block::Argmax, _) => "the same token, or a near tie".into(),
                    (_, Some(l)) => format!("{:.10}/{:.10}", l.rel_l2, l.max_abs_over_max_ref),
                    (_, None) => "all groups".into(),
                };
                println!(
                    "BLOCK {} path={path} cases={cases}/{wanted} rows={} rel_l2={:.10} \
                     peak={:.10} limit={limit} beyond={} rows_alone_beyond={} where=[{}] peak_where=[{}]",
                    block.name(),
                    tally.rows,
                    tally.rel.0,
                    tally.peak.0,
                    tally.over,
                    tally.alone,
                    tally.rel.1,
                    tally.peak.1
                );
                summary.add(
                    &format!("{}.{path}", block.name()),
                    cases,
                    tally.rel.0,
                    tally.peak.0,
                );
                if cases != wanted || (wanted == 0 && options.case.is_none()) {
                    let why = format!("{cases} of {wanted} calls compared");
                    self.finding(format!("coverage: {} ({path}): {why}", block.name()));
                }
            }
        }
        let rows = |block| -> usize {
            let of = self.tallies.iter().filter(|(key, _)| key.0 == block);
            of.map(|(_, tally)| tally.rows).sum()
        };
        let share = |part: usize, whole: usize| part as f64 / whole.max(1) as f64;
        let expert_rows = rows(Block::Experts);
        let e = &self.experts;
        println!(
            "EXPERTS rows={expert_rows} TIES={} share={:.6} MISSED={} at_a_near_tie={} \
             rows_with_a_near_tie={} share={:.6}",
            e.ties,
            share(e.ties, expert_rows),
            e.missed,
            e.unexplained,
            e.near,
            share(e.near, expert_rows)
        );
        let SelectionRows {
            over_budget,
            swapped,
            equal,
        } = self.selection;
        let part = share(swapped, over_budget);
        let limit = self.limits.by_block.get(&Block::Selection);
        let most = limit.map_or(0., |l| l.rel_l2);
        println!(
            "SELECTION rows_over_budget={over_budget} other_groups={swapped} of_equal_score={equal} share={part:.6} limit={most:.6}"
        );
        if part > most {
            self.finding(format!(
                "selection: {swapped} of {over_budget} rows over the budget chose other groups, \
                 limit {most:.6} of them"
            ));
        }
        if options.arbiter.is_some() {
            std::mem::take(&mut self.beside).print();
        }
        if self.rounding.own.cases > 0 {
            let r = &self.rounding;
            println!(
                "ROUNDING_SUM kv={} calls_beyond={} of_them_beyond_by_the_format_alone={}",
                options.format, r.calls, r.by_format
            );
            r.own.print("ROUNDING_SUM this format against rllm in BF16");
            r.bf16.print("ROUNDING_SUM rllm in BF16 against vLLM");
        }
        for (what, tally) in [
            "rllm against BF16 after every operation",
            "vLLM against gates in f32",
            "one of these two ways against the other",
        ]
        .iter()
        .zip(&self.mixer_ways)
        {
            println!(
                "FINAL_MIXER_CPU {what}: rel_l2={:.10} at {}, peak={:.10} at {} (printed only)",
                tally.rel.0, tally.rel.1, tally.peak.0, tally.peak.1
            );
        }
        println!("ARGMAX near_ties={}", self.near_argmax);
        let steps = std::mem::take(&mut self.steps);
        for (i, s) in steps.iter().enumerate() {
            println!(
                "PATH step={} rounds={} agree={} clear={} clear_agree={} same_before={} \
                 same_before_agree={}",
                i + 1,
                s.rounds,
                s.agree,
                s.clear,
                s.clear_agree,
                s.level,
                s.level_agree
            );
        }
        let rounds: usize = cases.iter().map(|c| c.rounds.len()).sum();
        let first = &steps[0];
        if first.rounds != rounds || first.clear == 0 {
            self.finding(format!(
                "path: {} of {rounds} rounds predicted, {} without a near tie",
                first.rounds, first.clear
            ));
        } else if (first.clear_agree as f64) < AGREEMENT * first.clear as f64 {
            self.finding(format!(
                "path: step 1 agrees in {} of {} rounds without a near tie",
                first.clear_agree, first.clear
            ));
        }
        if !self.findings.is_empty() {
            let n = self.findings.len();
            println!("MTP_FAILED findings={n}");
            return self.findings;
        }
        let what = match options.case {
            // One case is no verdict on the layer.
            Some(name) => format!("MTP_CASE_OK {name}"),
            None => "MTP_OK".into(),
        };
        println!(
            "{what} kv={} cases={} rounds={rounds} calls={} rows={} ties={}",
            options.format,
            cases.len(),
            cases.iter().flat_map(Case::calls).count(),
            rows_of(cases),
            self.experts.ties
        );
        self.findings
    }
}

impl Beside {
    fn print(self) {
        println!(
            "ARBITER Transformers judges experts, final_mixer and selection, vLLM all other blocks"
        );
        for (tally, who) in self.experts.iter().zip(BESIDE) {
            tally.print(&format!("ARBITER experts by row, {who}"));
        }
        let [vllm, other] = BESIDE;
        for (tally, who) in self.calls.iter().zip(["rllm", vllm, other]) {
            tally.print(&format!("ARBITER experts by call without ties, {who}"));
        }
        for (tally, who) in self.mixer.iter().zip(BESIDE) {
            tally.print(&format!("ARBITER final_mixer, {who}"));
        }
        for (mut apart, pair) in self.apart.into_iter().zip(PAIRS) {
            let mut far = apart.far.iter_mut().map(|far| {
                far.sort_by(f64::total_cmp);
                let at = |share: f64| {
                    let last = far.len().saturating_sub(1) as f64;
                    far.get((last * share) as usize).copied().unwrap_or(0.)
                };
                format!("{:.8}/{:.8}/{:.8}", at(0.5), at(0.99), at(1.))
            });
            let (scores, exact) = (far.next().unwrap(), far.next().unwrap());
            println!(
                "ARBITER selection, {pair}: rows={} other_groups={} share={:.6}, farthest swapped \
                 group from the cut as a share of the best score, median/99%/largest: {scores} by the \
                 scores of the reference, {exact} by exact scores (printed only)",
                apart.rows,
                apart.other,
                apart.other as f64 / apart.rows.max(1) as f64
            );
        }
    }
}

fn rows_of(cases: &[Case]) -> usize {
    cases.iter().flat_map(Case::calls).map(|c| c.settled).sum()
}
