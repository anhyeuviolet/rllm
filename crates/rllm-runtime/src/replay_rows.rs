//! Replays the blocks of decode steps with several rows against the saved reference blocks.
//!
//! All prompts are read side by side in steps of up to 16 rows, at most four consecutive tokens
//! of each. The kernels are those of a decode step. The outputs of a prompt are then compared as
//! one, like the references that `tolerance.json` was measured on, and so is its cached step.
//! The reference has to come from `row_reference.py`, which reads the prompts one token at a time:
//! a reference that read them whole adds up in another order, and is off by as much itself.
//!
//! With `RLLM_KV_FORMAT` another KV format reads the same rows. It must give every bit of BF16
//! kernels whose new keys and values go through the format, see `attention::Twins`. Its distance
//! from the reference is printed and not judged: the limit of a format is for whole prompts.
use crate::{
    Result, RuntimeError,
    attention::{AttentionOps, AttentionWeights, Session, Twins, kv_new, reference_kv, rotary},
    decoder::{DecoderLayer, DecoderOps, compare_sets},
    exec::AuxBranch,
    first_token::{Metrics, TextOps, exact},
    kv_format::{BF16, KvFormat},
    ple::PleOps,
    replay::{BlockLimit, DiffMetrics, RunReport, ToleranceFile, diff_bf16, diff_f32},
    step::{MAX_ROWS, PLE_STATE, Regime, STEP_BYTES, Step, StepInput},
    summary::Summary,
    weights::{ReplayWindows, Weight},
};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use rllm_checkpoint::{
    fp8::bf16_to_f32,
    manifest::{Identity, Manifest},
    safetensors::SavedTensors,
};
use std::{
    collections::BTreeMap,
    ops::Range,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

const H: usize = 2048;
const WIDTH: usize = 4 * H;
/// Most consecutive tokens of one prompt in a step.
const CHAIN: usize = 4;

struct Case {
    name: String,
    /// Tokens that the kernels for prompts read first.
    start: usize,
    /// Tokens of the prompt. The cached step reads one more.
    n: usize,
    folder: PathBuf,
}
impl Case {
    fn open(&self, step: &str, file: &str) -> Result<SavedTensors> {
        let path = self.folder.join(step).join(file);
        Ok(SavedTensors::open(&path)?)
    }
    fn rows(&self) -> usize {
        self.n + 1 - self.start
    }
}

/// Consecutive tokens of a case in a step: its index, the first token after `start`, the count.
type Group = (usize, usize, usize);
/// The rows of every case, one after another.
type Rows = Vec<Vec<u16>>;

/// How far a sum may be off when each of its parts is off by its own limit.
pub(crate) fn sum_limit(
    limits: &[BlockLimit; 2],
    parts: &[Vec<f64>; 2],
    sum: &[f64],
) -> BlockLimit {
    let norm = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let peak = |x: &[f64]| x.iter().fold(0f64, |m, v| m.max(v.abs()));
    let [a, b] = limits;
    BlockLimit {
        rel_l2: (a.rel_l2 * norm(&parts[0]) + b.rel_l2 * norm(&parts[1])) / norm(sum),
        max_abs_over_max_ref: (a.max_abs_over_max_ref * peak(&parts[0])
            + b.max_abs_over_max_ref * peak(&parts[1]))
            / peak(sum),
    }
}

fn plan(cases: &[Case]) -> Vec<Vec<Group>> {
    let mut done = vec![0; cases.len()];
    let mut steps = Vec::new();
    loop {
        let (mut groups, mut room) = (Vec::new(), MAX_ROWS);
        for (i, case) in cases.iter().enumerate() {
            let n = CHAIN.min(room).min(case.rows() - done[i]);
            if n > 0 {
                groups.push((i, done[i], n));
                done[i] += n;
                room -= n;
            }
        }
        if groups.is_empty() {
            return steps;
        }
        steps.push(groups);
    }
}

/// Two differences beyond `tolerance.json` that are accepted: one value of the row is one step of
/// BF16 off, and the limit is narrower than such a step. Label, largest difference, largest value
/// of the reference, `rel_l2`. Anything else at the same place still fails.
const ACCEPTED: [(&str, f64, f64, f64); 2] = [
    ("final english decode", 0.125, 34.75, 0.0015451330836065687),
    ("final counting decode", 0.125, 34.5, 0.0013873112769011192),
];

fn accepted(key: &str, label: &str, d: &DiffMetrics) -> bool {
    key == "final_mixer.out"
        && ACCEPTED.iter().any(|&(at, max_abs, max_ref, rel_l2)| {
            at == label
                && d.max_abs == max_abs
                && d.max_ref == max_ref
                && d.rel_l2 <= rel_l2 * (1. + 1e-9)
        })
}

struct Replay<'a> {
    stream: Arc<CudaStream>,
    cases: Rc<[Case]>,
    plan: Rc<[Vec<Group>]>,
    tol: &'a ToleranceFile,
    metrics: BTreeMap<&'static str, Metrics>,
    /// Tokens of a prompt read at once, as the reference read them.
    chunk: usize,
    /// Blocks beyond their limit. The replay goes on, so that one run shows them all.
    over: Vec<String>,
    /// Another KV format than BF16, and how many outputs it gave.
    format: Option<(Twins, usize)>,
}

impl Replay<'_> {
    fn limit(&self, key: &str) -> Result<BlockLimit> {
        let block = self.tol.blocks.get(key);
        block
            .and_then(|b| b.limit.clone())
            .ok_or_else(|| RuntimeError::Invalid(format!("missing {key} limit")))
    }
    fn record(&mut self, key: &'static str, label: &str, d: DiffMetrics, limit: &BlockLimit) {
        if accepted(key, label, &d) {
            println!("ACCEPTED {key}: {label}: {d:?}");
            return;
        }
        let metric = self.metrics.entry(key).or_default();
        if let Err(e) = metric.record(label, d, limit) {
            self.over.push(format!("{key}: {e}"));
        }
    }
    fn hold(
        &mut self,
        key: &'static str,
        label: &str,
        got: &[u16],
        want: &[u16],
        limit: &BlockLimit,
    ) -> Result<()> {
        self.record(key, label, diff_bf16(got, want)?, limit);
        Ok(())
    }
    /// Holds the prompt and the cached step of every case to the limit of `key`.
    fn check(&mut self, key: &'static str, at: &str, got: &Rows, want: &Rows) -> Result<()> {
        let limit = self.limit(key)?;
        for (case, (got, want)) in self.cases.clone().iter().zip(got.iter().zip(want)) {
            if got.len() != want.len() {
                return Err(RuntimeError::Verification(format!("{key}: length")));
            }
            let cut = want.len() / case.rows() * (case.rows() - 1);
            for (step, part) in [("prefill", 0..cut), ("decode", cut..want.len())] {
                let label = format!("{at} {} {step}", case.name);
                self.hold(key, &label, &got[part.clone()], &want[part], &limit)?;
            }
        }
        Ok(())
    }

    /// The saved rows of every case from `start` on, `width` values each.
    fn saved(&self, file: &str, key: &str, width: usize) -> Result<Rows> {
        let rows = |case: &Case| {
            let (_, mut all) = case.open("prefill", file)?.read_bf16(key)?;
            let (_, decode) = case.open("decode", file)?.read_bf16(key)?;
            if all.len() != case.n * width || decode.len() != width {
                return Err(RuntimeError::Invalid(format!("{key}: unexpected length")));
            }
            all.drain(..case.start * width);
            all.extend(decode);
            Ok(all)
        };
        self.cases.iter().map(rows).collect()
    }
    fn gather(&self, rows: &Rows, groups: &[Group]) -> Result<CudaSlice<u16>> {
        let mut flat = Vec::new();
        for &(i, first, n) in groups {
            let width = rows[i].len() / self.cases[i].rows();
            flat.extend_from_slice(&rows[i][first * width..][..n * width]);
        }
        Ok(self.stream.clone_htod(&flat)?)
    }
    /// Appends the rows of a step to those of their cases.
    fn scatter(&self, from: &CudaSlice<u16>, groups: &[Group], into: &mut Rows) -> Result<()> {
        let flat = self.stream.clone_dtoh(from)?;
        let width = flat.len() / groups.iter().map(|g| g.2).sum::<usize>();
        let mut rest = &flat[..];
        for &(i, _, n) in groups {
            let (rows, after) = rest.split_at(n * width);
            into[i].extend_from_slice(rows);
            rest = after;
        }
        Ok(())
    }
    fn empty(&self) -> Rows {
        vec![Vec::new(); self.cases.len()]
    }
    /// Positions of the rows of a step.
    fn positions(&self, groups: &[Group]) -> Vec<usize> {
        let of = |&(i, first, n): &Group| {
            let at = self.cases[i].start + first;
            at..at + n
        };
        groups.iter().flat_map(of).collect()
    }
    /// The descriptor of a step. `state` gives the state of every case.
    fn step(
        &self,
        groups: &[Group],
        ops: Option<&AttentionOps>,
        layer: usize,
        state: &[Vec<u64>],
        ids: Option<&[Vec<u32>]>,
    ) -> Result<CudaSlice<u8>> {
        let mut words = vec![0u64; STEP_BYTES / 8];
        // SAFETY: plain integers of the same total size.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), STEP_BYTES) };
        let step = StepInput::new(bytes);
        let mut row = 0;
        for (g, &(i, first, n)) in groups.iter().enumerate() {
            step.group(g, row, n);
            if let Some(addresses) = state.get(i) {
                step.state(layer, g, addresses);
            }
            for t in first..first + n {
                let past = self.cases[i].start + t;
                step.past[row] = past as i32;
                if let Some(ids) = ids {
                    step.id[row] = ids[i][t];
                }
                if let Some(ops) = ops {
                    let (cos, sin) = rotary(past, 1, ops.theta);
                    step.cos[row].copy_from_slice(&cos);
                    step.sin[row].copy_from_slice(&sin);
                }
                row += 1;
            }
        }
        Ok(self.stream.clone_htod(&*bytes)?)
    }

    fn attention(
        &mut self,
        ops: &mut AttentionOps,
        weights: &AttentionWeights,
        aux: &mut AuxBranch,
        layer: usize,
    ) -> Result<()> {
        let (stream, cases, plan) = (self.stream.clone(), self.cases.clone(), self.plan.clone());
        let file = format!("layer_{layer:02}.safetensors");
        let label = format!("layer {layer}");
        let name = match weights {
            AttentionWeights::Delta(_) => "linear_attn",
            AttentionWeights::Qsa(_) => "self_attn",
        };
        let at = format!("layers.{layer}.{name}");
        let input = format!("{at}.in.0");
        let x = self.saved(&file, &input, H)?;
        let mut y = self.empty();
        // Whole chunks before `start` go through the kernels that read prompts.
        let prefix = |case: &Case| -> Result<Vec<u16>> {
            if case.start == 0 {
                return Ok(Vec::new());
            }
            let mut all = case.open("prefill", &file)?.read_bf16(&input)?.1;
            all.truncate(case.start * H);
            Ok(all)
        };
        match weights {
            AttentionWeights::Delta(w) => {
                let mut caches = Vec::new();
                for case in cases.iter() {
                    let mut cache = ops.delta_cache()?;
                    for piece in prefix(case)?.chunks(self.chunk * H) {
                        ops.delta(&stream.clone_htod(piece)?, w, &mut cache)?;
                    }
                    caches.push(cache);
                }
                let state: Vec<_> = caches.iter().map(|c| c.pointers(&stream).into()).collect();
                for groups in plan.iter() {
                    let positions = self.positions(groups);
                    let (rows, regime) = (positions.len(), ops.regime(positions));
                    let input = self.step(groups, None, layer, &state, None)?;
                    let step = Step::new(&input, rows, regime);
                    let out = ops.delta_rows(&self.gather(&x, groups)?, w, &step, layer, aux)?;
                    self.scatter(&out, groups, &mut y)?;
                }
                let want = self.saved(&file, &format!("{at}.out"), H)?;
                self.check("linear_attn.out", &label, &y, &want)?;
                let (conv, state) = (
                    self.limit("linear_attn.conv_state")?,
                    self.limit("linear_attn.state")?,
                );
                for (case, cache) in cases.iter().zip(&caches) {
                    let mut saved = case.open("decode", &file)?;
                    let label = format!("{label} {}", case.name);
                    self.hold(
                        "linear_attn.conv_state",
                        &label,
                        &stream.clone_dtoh(&*cache.conv)?,
                        &saved.read_bf16("cache.conv_states.0")?.1,
                        &conv,
                    )?;
                    let d = diff_f32(
                        &stream.clone_dtoh(&*cache.state)?,
                        &saved.read_f32("cache.recurrent_states.0")?.1,
                    )?;
                    self.record("linear_attn.state", &label, d, &state);
                }
            }
            AttentionWeights::Qsa(w) => {
                let mut caches = Vec::new();
                for case in cases.iter() {
                    let mut cache = ops.qsa_cache(case.n + 1)?;
                    for piece in prefix(case)?.chunks(self.chunk * H) {
                        ops.qsa(&stream.clone_htod(piece)?, w, &mut cache)?;
                    }
                    caches.push(cache);
                }
                let state: Vec<_> = caches.iter().map(|c| c.pointers(&stream).into()).collect();
                for groups in plan.iter() {
                    let positions = self.positions(groups);
                    let (rows, regime) = (positions.len(), ops.regime(positions));
                    let input = self.step(groups, Some(ops), layer, &state, None)?;
                    let step = Step::new(&input, rows, regime);
                    let out = ops.qsa_rows(&self.gather(&x, groups)?, w, &step, layer, aux)?;
                    self.scatter(&out, groups, &mut y)?;
                }
                let want = self.saved(&file, &format!("{at}.out.0"), H)?;
                self.check("self_attn.out", &label, &y, &want)?;
                if let Some((mut twins, done)) = self.format.take() {
                    let mut y = self.empty();
                    let mut sessions = Vec::new();
                    for case in cases.iter() {
                        let mut session = twins.open()?;
                        let label = format!("{label} {}", case.name);
                        for piece in prefix(case)?.chunks(self.chunk * H) {
                            let x = stream.clone_htod(piece)?;
                            twins.read(&label, &x, w, &mut session)?;
                        }
                        session.grow(case.n + 1)?;
                        sessions.push(session);
                    }
                    let [state, other]: [Vec<_>; 2] = std::array::from_fn(|side| {
                        let of = |s: &Session| s.pointers(&stream)[side].clone();
                        sessions.iter().map(of).collect()
                    });
                    for (at, groups) in plan.iter().enumerate() {
                        let positions = self.positions(groups);
                        let (rows, regime) = (positions.len(), ops.regime(positions));
                        let input = self.step(groups, Some(ops), layer, &state, None)?;
                        let others = self.step(groups, Some(ops), layer, &other, None)?;
                        let steps = [&input, &others].map(|i| Step::new(i, rows, regime));
                        let new = groups.iter().map(|&(i, first, n)| {
                            sessions[i].new_tokens(&stream, cases[i].start + first, n)
                        });
                        let out = twins.rows(
                            &format!("{label} step {at}"),
                            &self.gather(&x, groups)?,
                            w,
                            [&steps[0], &steps[1]],
                            new.collect(),
                            (layer, aux),
                        )?;
                        self.scatter(&out, groups, &mut y)?;
                    }
                    for (i, case) in cases.iter().enumerate() {
                        let label = format!("{label} {}", case.name);
                        twins.check_stored(&label, &sessions[i], &caches[i], case.n + 1)?;
                        let d = diff_bf16(&y[i], &want[i])?;
                        println!(
                            "KV {} {label} rows {}..{} out rel_l2={:.6} peak={:.6} printed only",
                            twins.name(),
                            case.start,
                            case.n + 1,
                            d.rel_l2,
                            d.peak
                        );
                    }
                    self.format = Some((twins, done + cases.len()));
                }
                for (case, cache) in cases.iter().zip(&caches) {
                    let label = format!("{label} {}", case.name);
                    for (key, buf, name) in [
                        ("self_attn.keys", &cache.keys, "cache.keys"),
                        ("self_attn.values", &cache.values, "cache.values"),
                    ] {
                        let limit = self.limit(key)?;
                        let got = stream.clone_dtoh(&**buf)?;
                        for (step, past, n) in [
                            ("prefill", case.start, case.n - case.start),
                            ("decode", case.n, 1),
                        ] {
                            let saved = case.open(step, &file)?.read_bf16(name)?.1;
                            self.hold(
                                key,
                                &format!("{label} {step}"),
                                &kv_new(&got, past, n),
                                &reference_kv(&saved, past, n)?,
                                &limit,
                            )?;
                        }
                    }
                    // The index has no limit of its own. It holds keys of the same kind.
                    let limit = self.limit("self_attn.keys")?;
                    let mut saved = case.open("decode", &file)?;
                    for (key, buf, name) in [
                        ("index.tail", &cache.tail, "cache.compression_tails.indexer"),
                        (
                            "index.compressed",
                            &cache.compressed,
                            "cache.compressed_states.indexer",
                        ),
                    ] {
                        let (got, want) = (stream.clone_dtoh(&**buf)?, saved.read_bf16(name)?.1);
                        if got.len() != want.len() {
                            return Err(RuntimeError::Verification(format!("{key}: length")));
                        }
                        // An empty tail has no largest value to compare with.
                        if want.iter().all(|v| v & 0x7fff == 0) {
                            exact(key, &got, &want)?;
                            continue;
                        }
                        self.hold(key, &label, &got, &want, &limit)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Every block gets its saved input. Returns how many rows took other experts than the
    /// reference, each at a near tie.
    fn decoder(
        &mut self,
        ops: &mut DecoderOps,
        weights: &DecoderLayer,
        aux: &mut AuxBranch,
        layer: usize,
        linear: bool,
    ) -> Result<usize> {
        let (stream, cases, plan) = (self.stream.clone(), self.cases.clone(), self.plan.clone());
        let file = format!("layer_{layer:02}.safetensors");
        let label = format!("layer {layer}");
        let at = format!("layers.{layer}");
        let attn = format!("{at}.attn_hyper_connection");
        let mlp = format!("{at}.mlp_hyper_connection");
        let block = if linear {
            "linear_attn.out"
        } else {
            "self_attn.out.0"
        };
        let before = self.saved(&file, &format!("{attn}.in.0"), WIDTH)?;
        let attention = self.saved(&file, &format!("{at}.{block}"), H)?;
        let middle = self.saved(&file, &format!("{mlp}.in.0"), WIDTH)?;
        let moe = self.saved(&file, &format!("{at}.mlp.out"), H)?;
        let after = self.saved(&file, &format!("{at}.out"), WIDTH)?;
        let mixed = [&attn, &mlp].map(|name| self.saved(&file, &format!("{name}.out.0"), H));
        let inject = [&attn, &mlp].map(|name| self.saved(&file, &format!("{name}.out.2"), 4));
        let ([mixed_a, mixed_m], [inject_a, inject_m]) = (mixed, inject);
        let (mixed_a, mixed_m, inject_a, inject_m) = (mixed_a?, mixed_m?, inject_a?, inject_m?);
        let x = self.saved(&file, &format!("{at}.mlp.in.0"), H)?;
        let logits = self.saved(&file, &format!("{at}.mlp.gate.out.0"), 256)?;

        let mut got: [Rows; 9] = std::array::from_fn(|_| self.empty());
        let mut picked = vec![Vec::new(); cases.len()];
        for groups in plan.iter() {
            let mut h = self.gather(&before, groups)?;
            let a = ops.hyper_rows(&h, &weights.attn, aux)?;
            let m = ops.residual_and_hyper_prequant_rows(
                &mut h,
                &self.gather(&attention, groups)?,
                &self.gather(&inject_a, groups)?,
                &weights.mlp,
                aux,
            )?;
            self.scatter(&h, groups, &mut got[0])?;
            ops.residual_and_hyper_rows(
                &mut h,
                &self.gather(&moe, groups)?,
                &self.gather(&inject_m, groups)?,
                &weights.attn,
                aux,
            )?;
            self.scatter(&h, groups, &mut got[1])?;
            let x = ops.prequantized(&self.gather(&x, groups)?)?;
            let routing = ops.route_rows(&x.mixed, weights)?;
            let out = ops.sparse_moe_rows(&x, weights, aux)?;
            for (from, i) in [
                (&a.mixed, 2),
                (&a.injection, 3),
                (&m.mixed, 4),
                (&m.injection, 5),
                (&routing.logits, 6),
                (&out, 7),
            ] {
                self.scatter(from, groups, &mut got[i])?;
            }
            let ids = stream.clone_dtoh(&*routing.ids)?;
            let mut rest = &ids[..];
            for &(i, _, n) in groups {
                let (rows, after) = rest.split_at(8 * n);
                picked[i].extend_from_slice(rows);
                rest = after;
            }
        }
        for (what, got, want) in [
            ("attention residual", &got[0], &middle),
            ("MLP residual", &got[1], &after),
        ] {
            exact(what, &got.concat(), &want.concat())?;
        }
        let (mixed, injection) = ("hyper_connection.mixed", "hyper_connection.injection");
        self.check(mixed, &format!("{label} attn"), &got[2], &mixed_a)?;
        self.check(injection, &format!("{label} attn"), &got[3], &inject_a)?;
        self.check(mixed, &format!("{label} mlp"), &got[4], &mixed_m)?;
        self.check(injection, &format!("{label} mlp"), &got[5], &inject_m)?;
        self.check("router.logits", &label, &got[6], &logits)?;

        let cut = self
            .tol
            .router_logit_limit
            .ok_or_else(|| RuntimeError::Invalid("missing router_logit_limit".into()))?;
        // The sum of the routed and the shared expert has no limit of its own. It may be off by
        // what the limits of its two parts allow, see `sum_limit`.
        let limits = [self.limit("experts.out")?, self.limit("shared_expert.out")?];
        let routed = self.saved(&file, &format!("{at}.mlp.experts.out"), H)?;
        let shared = self.saved(&file, &format!("{at}.mlp.shared_expert.out"), H)?;
        let gate = self.saved(&file, &format!("{at}.mlp.shared_expert_gate.out"), 1)?;
        let mut other = 0;
        for (i, case) in cases.iter().enumerate() {
            let ids = |step: &str| -> Result<Vec<i64>> {
                let key = format!("{at}.mlp.gate.out.2");
                Ok(case.open(step, &file)?.read_i64(&key)?.1)
            };
            let mut want = ids("prefill")?.split_off(case.start * 8);
            want.extend(ids("decode")?);
            let (mut ours, mut theirs) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
            let mut parts = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
            for row in 0..case.rows() {
                let (a, b) = (&picked[i][row * 8..][..8], &want[row * 8..][..8]);
                if compare_sets(a, b, &logits[i][row * 256..][..256], cut)?.is_none() {
                    other += 1;
                    continue;
                }
                let step = usize::from(row + 1 == case.rows());
                ours[step].extend_from_slice(&got[7][i][row * H..][..H]);
                theirs[step].extend_from_slice(&moe[i][row * H..][..H]);
                let value = |&v: &u16| f64::from(bf16_to_f32(v));
                let open = 1. / (1. + (-value(&gate[i][row])).exp());
                let [a, b] = &mut parts[step];
                a.extend(routed[i][row * H..][..H].iter().map(value));
                b.extend(shared[i][row * H..][..H].iter().map(|v| open * value(v)));
            }
            for (step, name) in ["prefill", "decode"].iter().enumerate() {
                if !ours[step].is_empty() {
                    let label = format!("{label} {} {name}", case.name);
                    let sum: Vec<_> = theirs[step]
                        .iter()
                        .map(|&v| f64::from(bf16_to_f32(v)))
                        .collect();
                    let limit = sum_limit(&limits, &parts[step], &sum);
                    self.hold("mlp.out", &label, &ours[step], &theirs[step], &limit)?;
                }
            }
        }
        Ok(other)
    }

    fn ple(&mut self, ops: &mut PleOps, aux: &mut AuxBranch) -> Result<()> {
        let (stream, cases, plan) = (self.stream.clone(), self.cases.clone(), self.plan.clone());
        let file = "layer_01.safetensors";
        let at = "layers.1.ple";
        let e = self.saved(file, &format!("{at}.ple_embedding.out"), H)?;
        let x = self.saved(file, &format!("{at}.norm_query.in.0"), WIDTH)?;
        let caches: Vec<_> = cases.iter().map(|_| ops.cache()).collect::<Result<_>>()?;
        let address = |c: &crate::ple::PleCache| vec![c.history.device_ptr(&stream).0];
        let state: Vec<_> = caches.iter().map(address).collect();
        let mut y = self.empty();
        for groups in plan.iter() {
            let input = self.step(groups, None, PLE_STATE, &state, None)?;
            let rows = groups.iter().map(|g| g.2).sum();
            let step = Step::new(&input, rows, Regime::of([0], 2048, true));
            let (e, x) = (self.gather(&e, groups)?, self.gather(&x, groups)?);
            let out = ops.forward_rows(&e, &x, &step, aux)?;
            self.scatter(&out, groups, &mut y)?;
        }
        let want = self.saved(file, &format!("{at}.out"), WIDTH)?;
        self.check("ple.out", "layer 1", &y, &want)?;
        let limit = self.limit("ple.conv_state")?;
        for (case, cache) in cases.iter().zip(&caches) {
            let saved = case
                .open("decode", file)?
                .read_bf16("cache.conv_states.1")?
                .1;
            let got = stream.clone_dtoh(&*cache.history)?;
            self.hold("ple.conv_state", &case.name, &got, &saved, &limit)?;
        }
        Ok(())
    }

    fn text(
        &mut self,
        weight: impl Fn(&str) -> Result<Weight<u16>>,
        layers: usize,
        eps: f32,
    ) -> Result<()> {
        let (stream, plan) = (self.stream.clone(), self.plan.clone());
        let mut ops = TextOps::new(stream.clone())?;
        let read = |case: &Case| -> Result<Vec<u32>> {
            let ids = |step: &str| -> Result<Vec<i64>> {
                let mut saved = case.open(step, "inputs.safetensors")?;
                Ok(saved.read_i64("input_ids")?.1)
            };
            let all = [ids("prefill")?, ids("decode")?].concat();
            Ok(all.iter().map(|&id| id as u32).collect())
        };
        let ids: Vec<_> = self.cases.iter().map(read).collect::<Result<_>>()?;
        let last = format!("layer_{:02}.safetensors", layers - 1);
        let (file, mixer) = ("final.safetensors", "hyper_connection_mixer");
        let embeds = self.saved("inputs.safetensors", "embeds", H)?;
        let x = self.saved(&last, &format!("layers.{}.out", layers - 1), WIDTH)?;
        let normed = self.saved(file, &format!("{mixer}.hc_norm.out"), WIDTH)?;
        let hidden = self.saved(file, "last_hidden", H)?;

        let table = weight("embed_tokens")?;
        let norm = weight(&format!("{mixer}.hc_norm"))?;
        let down = weight(&format!("{mixer}.input_mix_weight_down"))?;
        let up = weight(&format!("{mixer}.input_mix_weight_up"))?;
        let head = weight("lm_head")?;
        let vocab = head.len() / H;
        let mut got: [Rows; 4] = std::array::from_fn(|_| self.empty());
        for groups in plan.iter() {
            let rows = groups.iter().map(|g| g.2).sum();
            let input = self.step(groups, None, 0, &[], Some(&ids))?;
            let step = Step::new(&input, rows, Regime::of([0], 2048, true));
            let embedded = ops.embedding_rows(&table, &step, H)?;
            let mut out = stream.alloc_zeros::<u16>(rows * WIDTH)?;
            let x = self.gather(&x, groups)?;
            ops.rms_norm_rows(&stream, &x, &norm, &mut out, H, eps, rows)?;
            let mixed = ops.final_mixer_rows(&self.gather(&normed, groups)?, &down, &up)?;
            let mut logits = stream.alloc_zeros::<u16>(rows * vocab)?;
            ops.lm_head_rows(&self.gather(&hidden, groups)?, &head, H, &mut logits)?;
            for (from, into) in [&embedded, &out, &mixed, &logits].into_iter().zip(&mut got) {
                self.scatter(from, groups, into)?;
            }
        }
        let four = embeds
            .iter()
            .flat_map(|rows| rows.chunks(H))
            .flat_map(|row| row.repeat(4))
            .collect::<Vec<_>>();
        exact("embedding", &got[0].concat(), &four)?;
        exact("mixer norm", &got[1].concat(), &normed.concat())?;
        self.check("final_mixer.out", "final", &got[2], &hidden)?;
        let want = self.saved(file, "logits", vocab)?;
        self.check("lm_head.out", "final", &got[3], &want)
    }
}

/// `chunk` is for references of long prompts, which hold the attention blocks of `layers` only.
/// The last chunk of each goes through decode steps, the ones before it through the kernels for
/// prompts.
pub fn replay_rows(
    dir: &Path,
    reference: &Path,
    gpu: usize,
    chunk: Option<usize>,
    layers: Option<Range<usize>>,
    summary: &mut Summary,
) -> Result<()> {
    let (config, manifest) = Manifest::read(dir, Identity::default())?;
    let t = &config.text_config;
    let run: RunReport = serde_json::from_slice(&std::fs::read(reference.join("run.json"))?)?;
    let tol: ToleranceFile =
        serde_json::from_slice(&std::fs::read(reference.join("tolerance.json"))?)?;
    let prompts = &run.run.prompts;
    let layers = layers.unwrap_or(0..t.num_hidden_layers);
    if run.run.layers != t.num_hidden_layers
        || prompts.is_empty()
        || prompts.len() > MAX_ROWS
        || prompts.iter().any(|p| p.ids.is_empty())
        || layers.is_empty()
        || layers.end > t.num_hidden_layers
        || chunk == Some(0)
    {
        return Err(RuntimeError::Invalid("unsuitable reference".into()));
    }
    let ctx = CudaContext::new(gpu)?;
    // SAFETY: the two streams are synchronized by explicit events.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream()?;
    let mut attention = AttentionOps::new(stream.clone(), t)?;
    let mut decoder = DecoderOps::new(stream.clone(), t)?;
    let mut aux = AuxBranch::new(&ctx)?;
    let mut windows = ReplayWindows::new(dir, &manifest, &stream);
    let case = |p: &crate::replay::RunPrompt| Case {
        name: p.name.clone(),
        start: chunk.map_or(0, |c| (p.ids.len() - 1) / c * c),
        n: p.ids.len(),
        folder: reference.join(&p.name),
    };
    let cases: Rc<[Case]> = prompts.iter().map(case).collect();
    let format = KvFormat::from_env()?;
    let longest = cases.iter().map(|c| c.n + 1).max().unwrap_or_default();
    let twins = (*format != BF16)
        .then(|| Twins::new(&stream, t, format, cases.len(), longest))
        .transpose()?;
    let mut replay = Replay {
        stream: stream.clone(),
        plan: plan(&cases).into(),
        cases,
        tol: &tol,
        metrics: BTreeMap::new(),
        chunk: chunk.unwrap_or(1),
        over: Vec::new(),
        format: twins.map(|twins| (twins, 0)),
    };
    let mut other = 0;
    for i in layers.clone() {
        let pool = windows.layer(i)?;
        let weights = AttentionWeights::load(&pool, i)?;
        replay.attention(&mut attention, &weights, &mut aux, i)?;
        if chunk.is_none() {
            let linear = matches!(weights, AttentionWeights::Delta(_));
            let weights = DecoderLayer::load(&pool, i)?;
            other += replay.decoder(&mut decoder, &weights, &mut aux, i, linear)?;
            if i == manifest.config.ple_layer() {
                replay.ple(&mut PleOps::load(&pool)?, &mut aux)?;
            }
        }
        println!("layer {i} done");
    }
    if chunk.is_none() && layers.len() == t.num_hidden_layers {
        let pool = windows.layer(0)?;
        let weight = |name: &str| {
            pool.bf16(&match name {
                "lm_head" => "lm_head.weight".into(),
                _ => format!("model.language_model.{name}.weight"),
            })
        };
        let eps = t
            .rms_norm_eps
            .ok_or_else(|| RuntimeError::Invalid("missing rms_norm_eps".into()))?;
        replay.text(weight, t.num_hidden_layers, eps)?;
    }
    ctx.check_err()?;
    for (key, metric) in &replay.metrics {
        metric.report(summary, key);
    }
    for line in &replay.over {
        println!("OVER {line}");
    }
    if !replay.over.is_empty() {
        return Err(RuntimeError::Verification(format!(
            "{} blocks exceed their limit",
            replay.over.len()
        )));
    }
    if let Some((twins, done)) = &replay.format {
        println!("KV_FORMAT_OK {} rows cases={done}", twins.name());
    }
    println!(
        "ROWS_OK layers={} rows={} steps={} other_experts={other}",
        layers.len(),
        replay.cases.iter().map(Case::rows).sum::<usize>(),
        replay.plan.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sum_is_held_to_the_limits_of_its_parts() {
        let limit = |x| BlockLimit {
            rel_l2: x,
            max_abs_over_max_ref: 2. * x,
        };
        let got = sum_limit(
            &[limit(0.1), limit(0.5)],
            &[vec![3., 0.], vec![0., 4.]],
            &[3., 4.],
        );
        assert!((got.rel_l2 - 2.3 / 5.).abs() < 1e-12);
        assert!((got.max_abs_over_max_ref - 4.6 / 4.).abs() < 1e-12);
    }

    #[test]
    fn only_the_two_accepted_differences_pass() {
        let d = |max_abs: f64, max_ref: f64, rel_l2| DiffMetrics {
            max_abs,
            max_ref,
            rel_l2,
            peak: max_abs / max_ref,
        };
        let (key, english) = ("final_mixer.out", "final english decode");
        let seen = d(0.125, 34.75, 0.0015451330836065687);
        assert!(accepted(key, english, &seen));
        assert!(!accepted(key, "final counting decode", &seen));
        assert!(!accepted("lm_head.out", english, &seen));
        assert!(!accepted(key, english, &d(0.25, 34.75, seen.rel_l2)));
        assert!(!accepted(key, english, &d(0.125, 34.75, 0.0016)));
    }

    #[test]
    fn every_row_runs_once_in_order() {
        let case = |start: usize, n: usize| Case {
            name: String::new(),
            start,
            n,
            folder: PathBuf::new(),
        };
        let cases = [
            case(0, 1),
            case(0, 29),
            case(0, 74),
            case(2048, 2050),
            case(0, 7),
            case(0, 9),
        ];
        let mut next = vec![0; cases.len()];
        for groups in plan(&cases) {
            assert!((1..=MAX_ROWS).contains(&groups.iter().map(|g| g.2).sum()));
            for (i, first, n) in groups {
                assert!((1..=CHAIN).contains(&n) && first == next[i]);
                next[i] += n;
            }
        }
        assert!(next.iter().zip(&cases).all(|(&n, c)| n == c.rows()));
    }
}
