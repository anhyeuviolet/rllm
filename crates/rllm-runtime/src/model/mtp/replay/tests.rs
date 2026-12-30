//! A recording made up on the CPU in the format of vLLM's, which the replay must accept, and must
//! refuse with the name of the block once something in it is damaged.
//!
//! The answers do not come from the kernels under test: embedding, fusion, mixers, attention with
//! its selection, `lm_head` and the sums are computed here, with the roundings of the reference or
//! with those of vLLM's fused kernels. Only the routed and the shared expert come from rllm,
//! through the separate kernels of `DecoderOps::separate` instead of the fused ones.
//!
//! The CPU has much to compute here, too much for the debug build of `regress.sh`, which skips
//! `full_scale_`. By hand, with 9 GB free on the card, in about four minutes:
//! `cargo test --release -p rllm-runtime --lib full_scale_mtp_replay -- --ignored --nocapture`.
use super::*;
use crate::{
    attention::mtp_replay::{HostAttention, select},
    decoder::mtp_replay::NoiseExperts,
    kv_format::{BF16, FP4, FP8},
    model::testing::Fixture,
};
use recording::{VOCAB, tensors};
use rllm_checkpoint::safetensors::{SavedDtype, SavedTensors};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

const CAPACITY: usize = 4_200;

/// The limits of `ref/20261215-0558/tolerance.json`, with that of the selection as
/// `long_blocks.py` adds it from `second/long_blocks.json`.
fn tolerance() -> Value {
    let limit = |a: f64, b: f64| json!({"limit": {"rel_l2": a, "max_abs_over_max_ref": b}});
    json!({
        "router_logit_limit": 0.25,
        "blocks": {
            "experts.out": limit(0.00239999545738101, 0.012422360248447204),
            "shared_expert.out": limit(0.011275476776063442, 0.03723404255319149),
            "final_mixer.out": limit(0.0024885290767997503, 0.0031645569620253164),
            "hyper_connection.mixed": limit(0.009806535206735134, 0.027522935779816515),
            "lm_head.out": limit(0.00020815896277781576, 0.010810810810810811),
            "self_attn.out": limit(0.020053645595908165, 0.02643327067669173),
            "self_attn.selection": limit(2. * 333. / 19_480., 2. * 0.0021414649672806263),
        }
    })
}

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        self.0 >> 33
    }
    fn id(&mut self) -> u32 {
        (self.next() % VOCAB as u64) as u32
    }
    /// Hidden rows for a prompt of `tokens` tokens.
    fn hidden(&mut self, tokens: usize, past: usize, rows: usize) -> Vec<u16> {
        let mut all = Vec::new();
        for position in past..past + rows {
            let noise = self.values(WIDTH);
            all.extend(match topic(tokens, position) {
                None => noise,
                Some(topic) => {
                    let about = Self(5 + topic).values(WIDTH);
                    let pairs = cpu::widen(&about).into_iter().zip(cpu::widen(&noise));
                    cpu::narrow(&pairs.map(|(a, n)| a + 0.5 * n).collect::<Vec<_>>())
                }
            });
        }
        all
    }
    /// The token after a position.
    fn token(&mut self, tokens: usize, position: usize) -> u32 {
        match topic(tokens, position) {
            None => self.id(),
            Some(topic) => 1000 + topic as u32,
        }
    }
    /// BF16 values in [-1, 1).
    fn values(&mut self, n: usize) -> Vec<u16> {
        let value = |_| (self.next() % (1 << 24)) as f32 / (1 << 23) as f32 - 1.;
        cpu::narrow(&(0..n).map(value).collect::<Vec<_>>())
    }
}

/// `block` added to every branch by its weight. `fused` as in [`cpu::Mixer::mix`].
fn combine(x: &[u16], block: &[f32], injection: &[f32], fused: bool) -> Vec<u16> {
    let step = |x: f32| if fused { x } else { cpu::round(x) };
    let add = |(i, &x): (usize, &u16)| {
        let weight = step(2. * cpu::sigmoid(step(injection[i / H] / 4.)));
        bf16_to_f32(x) + step(step(block[i / WIDTH * H + i % H]) * weight)
    };
    cpu::narrow(&x.iter().enumerate().map(add).collect::<Vec<_>>())
}

struct Host {
    fuse: cpu::Fuse,
    mixers: [cpu::Mixer; 2],
    last: cpu::Mixer,
    /// Whether to round as vLLM's fused kernels do.
    fused: bool,
    attention: HostAttention,
    index: HostIndex,
    lm_head: Vec<u16>,
}

impl Host {
    fn new(model: &Model<'_>, mtp: &Mtp, fused: bool) -> Result<Self> {
        let stream = &model.stream;
        let host =
            |w: &Weight<u16>| -> Result<Vec<f32>> { Ok(cpu::widen(&stream.clone_dtoh(&**w)?)) };
        let eps = model.eps;
        let w = &mtp.weights;
        let decoder = &w.layer;
        let mixer = |[norm, down, up, inject]: [Vec<f32>; 4]| cpu::Mixer {
            norm,
            down,
            up,
            inject,
            hidden: H,
            eps,
        };
        Ok(Self {
            fuse: cpu::Fuse {
                norms: [host(&w.norms[0])?, host(&w.norms[1])?],
                fc: [host(&w.fc[0])?, host(&w.fc[1])?],
                hidden: H,
                eps,
            },
            mixers: [
                mixer(decoder.attn.host(stream)?),
                mixer(decoder.mlp.host(stream)?),
            ],
            last: final_mixer(model, mtp)?,
            fused,
            attention: HostAttention::new(&model.attention, &mtp.weights.attention)?,
            index: HostIndex::new(&model.attention, &mtp.weights.attention)?,
            lm_head: stream.clone_dtoh(&*Head::of(&model.head)?.lm_head)?,
        })
    }

    fn logits(&self, row: &[u16]) -> Vec<u16> {
        let x = cpu::widen(row);
        let mut out = vec![0f32; VOCAB];
        cpu::by_rows(&mut out, 1, |first, piece| {
            for (j, out) in piece.iter_mut().enumerate() {
                *out = cpu::dot(&x, &cpu::widen(&self.lm_head[(first + j) * H..][..H]));
            }
        });
        cpu::narrow(&out)
    }

    /// Embedding, the two parts of the fusion, their sum, and what the attention reads.
    fn before_attention(
        &self,
        model: &Model<'_>,
        ids: &[u32],
        hidden: &[u16],
    ) -> Result<[Vec<u16>; 5]> {
        let mut embedding = Vec::new();
        for &id in ids {
            let row = model.embed.slice(id as usize * H..(id as usize + 1) * H);
            embedding.extend(model.stream.clone_dtoh(&row)?);
        }
        let [e, h] = self.fuse.parts(&embedding, hidden);
        let sum = recorded_sum(&e, &h);
        let attn_in = self.mixers[0].mix(&sum, self.fused).0;
        Ok([embedding, e, h, sum, attn_in])
    }

    /// Hidden rows of noise, whose selections beyond the budget have no near tie at their cut: there
    /// the card and the CPU may differ, and so few rows allow no difference.
    fn hidden(
        &mut self,
        model: &Model<'_>,
        random: &mut Random,
        history: &[u16],
        ids: &[u32],
        (tokens, past): (usize, usize),
    ) -> Result<Vec<u16>> {
        let least = topic(tokens, past).map_or(0.002, |_| 0.004);
        for _ in 0..2_000 {
            let hidden = random.hidden(tokens, past, ids.len());
            if (past + ids.len()) / 4 <= GROUPS {
                return Ok(hidden);
            }
            let [.., attn_in] = self.before_attention(model, ids, &hidden)?;
            let history = [history, &attn_in].concat();
            let mut clear = |at: usize| {
                let mut scores = self.index.scores(&history, at);
                scores.sort_by(|a, b| b.total_cmp(a));
                let cut = scores.get(GROUPS).map(|out| scores[GROUPS - 1] - out);
                cut.is_none_or(|cut| cut > least * scores[0])
            };
            let all = (past..past + ids.len()).all(&mut clear);
            self.index.rewind(past);
            if all {
                return Ok(hidden);
            }
        }
        Err(invalid("no hidden rows without a near tie"))
    }

    /// The settled rows of a call. A later step reads the selection `chosen`, made at a position.
    #[allow(clippy::too_many_arguments)]
    fn call(
        &mut self,
        model: &mut Model<'_>,
        mtp: &Mtp,
        history: &mut Vec<u16>,
        ids: &[u32],
        hidden: Vec<u16>,
        past: usize,
        chosen: Option<(Vec<i32>, usize)>,
        sampled: bool,
    ) -> Result<Values> {
        let n = ids.len();
        let [embedding, fc_embedding, fc_hidden, sum, attn_in] =
            self.before_attention(model, ids, &hidden)?;
        let (_, injection) = self.mixers[0].mix(&sum, self.fused);
        let (groups, seen) = match chosen {
            Some((groups, at)) => (groups, vec![at]),
            None => {
                self.attention.write(&attn_in, past);
                history.extend_from_slice(&attn_in);
                let of = |at: usize| match (at + 1) / 4 {
                    // vLLM names the groups in no certain order.
                    all @ 0..=GROUPS => {
                        let mut ids: Vec<i32> = (0..all as i32).rev().collect();
                        ids.resize(GROUPS, -1);
                        ids
                    }
                    _ => select(&self.index.scores(history, at)),
                };
                let groups = (past..past + n).flat_map(of).collect();
                (groups, (past..past + n).collect::<Vec<_>>())
            }
        };
        let attn_out = self.attention.read(&attn_in, past, &groups, &seen);
        let middle = combine(&sum, &cpu::widen(&attn_out), &injection, self.fused);
        let (mlp_in, injection) = self.mixers[1].mix(&middle, self.fused);
        let x = model.stream.clone_htod(&mlp_in)?;
        let layer = &mtp.weights.layer;
        let [routed, shared, gate] = model.decoder.separate(&x, layer, n <= ROWS)?;
        let block: Vec<f32> = routed
            .iter()
            .zip(&shared)
            .enumerate()
            .map(|(i, (&r, &s))| {
                bf16_to_f32(r) + cpu::sigmoid(bf16_to_f32(gate[i / H])) * bf16_to_f32(s)
            })
            .collect();
        let multi_out = combine(&middle, &block, &injection, self.fused);
        let (single_out, _) = self.last.mix(&multi_out, self.fused);
        Ok(Values {
            logits: if sampled {
                self.logits(last(&single_out, H))
            } else {
                Vec::new()
            },
            selected_at: seen.iter().map(|&p| p as i64).collect(),
            hidden,
            embedding,
            fc_embedding,
            fc_hidden,
            attn_in,
            attn_out,
            mlp_in,
            routed,
            shared,
            gate,
            multi_out,
            single_out,
            groups,
        })
    }
}

/// Writes the cases and their calls.
struct Writer {
    root: PathBuf,
    number: usize,
    random: Random,
    lines: Vec<String>,
}

impl Writer {
    /// `v` with rejected rows after it, up to `rows`.
    fn call(&mut self, case: &str, step: usize, ids: &[u32], past: usize, rows: usize, v: &Values) {
        self.number += 1;
        let (n, sampled) = (ids.len(), !v.logits.is_empty());
        let mut ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
        let mut positions: Vec<i64> = (past..past + n).map(|p| p as i64).collect();
        let mut selected_at = v.selected_at.clone();
        let mut groups = v.groups.clone();
        while ids.len() < rows {
            // vLLM leaves the position of a rejected row as it was, or as any other.
            let odd = self.number.is_multiple_of(3);
            positions.push(if odd { 3 } else { (past + ids.len()) as i64 });
            selected_at.push(3);
            ids.push(self.random.id() as i32);
            groups.extend([7; GROUPS]);
        }
        let mut items = Vec::new();
        for (name, _, shape) in tensors(rows, sampled) {
            let bytes: Vec<u8> = match name {
                "input_ids" => ids.iter().flat_map(|v| v.to_le_bytes()).collect(),
                "positions" => positions.iter().flat_map(|v| v.to_le_bytes()).collect(),
                "topk_positions" => selected_at.iter().flat_map(|v| v.to_le_bytes()).collect(),
                "topk_indices" => groups.iter().flat_map(|v| v.to_le_bytes()).collect(),
                name => {
                    let from = match name {
                        "hidden_states" => &v.hidden,
                        "embedding" => &v.embedding,
                        "fc_embedding" => &v.fc_embedding,
                        "fc_hidden" => &v.fc_hidden,
                        "attn_in" => &v.attn_in,
                        "attn_out" => &v.attn_out,
                        "mlp_in" => &v.mlp_in,
                        "mlp_routed" => &v.routed,
                        "mlp_shared" => &v.shared,
                        "mlp_shared_gate" => &v.gate,
                        "multi_out" => &v.multi_out,
                        "single_out" => &v.single_out,
                        "logits" => &v.logits,
                        other => panic!("{other}"),
                    };
                    let mut all = from.clone();
                    let wanted = shape.iter().product::<u64>() as usize;
                    all.extend(self.random.values(wanted - from.len()));
                    all.iter().flat_map(|v| v.to_le_bytes()).collect()
                }
            };
            items.push((name, shape, bytes));
        }
        let folder = self.root.join("answers").join(case);
        fs::create_dir_all(&folder).unwrap();
        save(
            &folder.join(format!("call-{:05}.safetensors", self.number)),
            items,
        );
        let line = json!({
            "n": self.number, "skip_topk": step > 1, "spec_step_idx": 0, "rows": rows,
            "positions": positions, "sampled": sampled,
            "sampled_row": sampled.then_some(n - 1), "input_ids": ids,
        });
        self.lines.push(line.to_string());
    }
}

fn save(path: &Path, items: Vec<(&str, Vec<u64>, Vec<u8>)>) {
    let (mut header, mut payload) = (BTreeMap::new(), Vec::new());
    for (name, shape, bytes) in items {
        let begin = payload.len();
        payload.extend_from_slice(&bytes);
        let dtype = match name {
            "input_ids" | "topk_indices" | "groups" | "groups_in_pieces" => "I32",
            "positions" | "topk_positions" | "stamps" => "I64",
            "scores" | "exact_scores" => "F32",
            _ => "BF16",
        };
        let offsets = [begin, payload.len()];
        header.insert(
            name,
            json!({"dtype": dtype, "shape": shape, "data_offsets": offsets}),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut raw = (header.len() as u64).to_le_bytes().to_vec();
    raw.extend(header);
    raw.extend(payload);
    fs::write(path, raw).unwrap();
}

/// The made-up MTP layer with weights of the size of trained ones. `experts` has to outlive it.
fn made_up(
    model: &Model<'_>,
    experts: &mut Option<NoiseExperts>,
    format: &'static KvFormat,
) -> Result<Mtp> {
    let (s, t) = (&model.stream, &model.manifest.config.text_config);
    let experts = &*experts.insert(NoiseExperts::new(s, t)?);
    let mut weights = MtpWeights::made_up(model)?;
    weights.layer = weights.layer.tamed(s, experts)?;
    weights.attention = weights.attention.tamed()?;
    for w in &mut weights.fc {
        cpu::tame(w, H, 1.)?;
    }
    for w in weights.norms.iter_mut().chain(&mut weights.mixer[..1]) {
        cpu::tame(w, 3, 0.2)?;
    }
    // A few large values in every row, as trained layers have them. One step of BF16 in the topmost
    // power of two is more than the limit of the final mixer, so that few values may lie there.
    let mut norm = model.stream.clone_dtoh(&*weights.mixer[0])?;
    for column in (0..WIDTH)
        .step_by(H)
        .flat_map(|branch| (1..9).map(move |i| branch + 211 * i))
    {
        norm[column] = cpu::narrow(&[31.])[0];
    }
    weights.mixer[0] = model.stream.clone_htod(&norm)?.into();
    cpu::tame(&mut weights.mixer[1], WIDTH, 4.)?;
    cpu::tame(&mut weights.mixer[2], 256, 3.)?;
    let pages = 2 * Mtp::layout(model, format, CAPACITY)?.pages(CAPACITY as u64);
    Mtp::new(
        model,
        weights,
        format,
        CAPACITY,
        2,
        pages,
        crate::model::mtp::DraftHead::Bf16,
    )
}

/// Name, tokens of the prompt, and the rows that settle in each later window.
type Plan = (&'static str, usize, &'static [usize]);

/// The first case stays below the budget, the second begins with a chunk of its own, crosses the
/// budget and goes on beyond it.
const PLANS: [Plan; 3] = [
    ("short", 39, &[3, 4, 1, 4, 2, 1, 3, 4, 2]),
    ("one_token", 1, &[1, 1, 2, 4, 3, 4, 4]),
    ("long", 2_053, &[4, 1, 3, 2, 4, 4, 1, 2]),
];

/// Reaches more than 1,024 groups, where other kernels score them. Its groups have two topics, see
/// [`topic`]. Rows of the chunks still have near ties at their cut, the windows of one row have none.
const LONGER: Plan = ("longer", 4_097, &[1; 12]);

/// What the tokens at a position are about, in a prompt of more than two chunks. The last row of
/// the prompt and the windows ask for topic 0, which 511 of the 1,024 groups before them have.
/// So the cut at 512 groups lies where the scores are far apart. In noise it would lie where they
/// are closest, and the card and the CPU choose differently in most rows.
fn topic(tokens: usize, position: usize) -> Option<u64> {
    let group = position / 4;
    let first = group >= 1024 || (group > 0 && group.is_multiple_of(2));
    (tokens > 2 * PREFILL_CHUNK).then_some(u64::from(!first))
}

fn record(
    model: &mut Model<'_>,
    mtp: &Mtp,
    root: &Path,
    plans: &[Plan],
    fused: bool,
) -> Result<()> {
    let mut host = Host::new(model, mtp, fused)?;
    let mut to = Writer {
        root: root.into(),
        number: 0,
        random: Random(20_261_222),
        lines: Vec::new(),
    };
    let mut prompts = Vec::new();
    for &(name, tokens, windows) in plans {
        let after = |position: usize| to.random.token(tokens, position);
        let prompt: Vec<u32> = [0].into_iter().chain((0..tokens - 1).map(after)).collect();
        host.index.rewind(0);
        to.lines.clear();
        let (mut history, mut past) = (Vec::new(), 0);
        while past + PREFILL_CHUNK < tokens {
            let ids = &prompt[past + 1..past + 1 + PREFILL_CHUNK];
            let hidden = to.random.hidden(tokens, past, ids.len());
            let v = host.call(model, mtp, &mut history, ids, hidden, past, None, false)?;
            to.call(name, 1, ids, past, ids.len(), &v);
            past += ids.len();
        }
        let mut drafted = Vec::new();
        for settled in [tokens - past].iter().chain(windows) {
            let first = drafted.is_empty();
            let ids: Vec<u32> = if first {
                let rest = prompt[past + 1..].iter().copied();
                rest.chain([to.random.token(tokens, tokens - 1)]).collect()
            } else {
                // The accepted predictions, then a token that was not predicted.
                let accepted = drafted[..settled - 1].iter().copied();
                let next = to.random.token(tokens, past + settled - 1);
                accepted.chain([next]).collect()
            };
            let hidden = host.hidden(model, &mut to.random, &history, &ids, (tokens, past))?;
            let v = host.call(model, mtp, &mut history, &ids, hidden, past, None, true)?;
            to.call(name, 1, &ids, past, if first { *settled } else { 4 }, &v);
            past += settled;
            let chosen = last(&v.groups, GROUPS).to_vec();
            drafted = vec![best(&v.logits).2[0]];
            let mut hidden = last(&v.multi_out, WIDTH).to_vec();
            for step in 2..=3 {
                let ids = [drafted[step - 2]];
                let (at, chosen) = (past + step - 2, Some((chosen.clone(), past - 1)));
                let v = host.call(model, mtp, &mut history, &ids, hidden, at, chosen, true)?;
                to.call(name, step, &ids, at, 1, &v);
                hidden = v.multi_out.clone();
                drafted.push(best(&v.logits).2[0]);
            }
        }
        if name == "short" {
            // The step that vLLM had queued when the answer ended.
            to.number += 1;
            let line = json!({
                "n": to.number, "skip_topk": false, "rows": 4, "positions": [9, 8, 1, 2],
                "sampled": false, "sampled_row": null, "input_ids": [0, 0, 0, 0],
            });
            to.lines.push(line.to_string());
        }
        fs::write(
            root.join("answers").join(name).join("calls.jsonl"),
            to.lines.join("\n") + "\n",
        )?;
        prompts.push(json!({"name": name, "ids": prompt}));
    }
    fs::write(root.join("cases.json"), Value::from(prompts).to_string())?;
    Ok(())
}

/// The bytes of a file before a damage, put back at the end.
struct Damage(PathBuf, Vec<u8>);
impl Damage {
    fn new(path: PathBuf, change: impl FnOnce(&mut Vec<u8>)) -> Self {
        let old = fs::read(&path).unwrap();
        let mut new = old.clone();
        change(&mut new);
        assert!(new != old, "nothing was damaged");
        fs::write(&path, new).unwrap();
        Self(path, old)
    }
    /// Changes the bytes of one row of a tensor.
    fn row(path: PathBuf, tensor: &str, row: usize, change: impl FnOnce(&mut [u8])) -> Self {
        let range = place(&path, tensor, row);
        Self::new(path, |bytes| change(&mut bytes[range]))
    }
}
impl Drop for Damage {
    fn drop(&mut self) {
        fs::write(&self.0, &self.1).unwrap();
    }
}

/// The bytes of a row in the file.
fn place(path: &Path, tensor: &str, row: usize) -> std::ops::Range<usize> {
    let file = SavedTensors::open(path).unwrap();
    let meta = file.resolve(tensor).unwrap().1;
    let width = (meta.bytes / meta.shape[0]) as usize;
    let first = meta.file_offset as usize + row * width;
    first..first + width
}

/// The first group that the indexer dropped for the first row of `window`.
fn next_group(window: &Call, case: &Case, index: &mut HostIndex) -> [u8; 4] {
    let mut history = Vec::new();
    let first = case.rounds.iter().map(|round| &round[0]);
    for call in case.chunks.iter().chain(first) {
        history.extend(Reader::open(call).unwrap().bf16("attn_in").unwrap());
        if call.n == window.n {
            break;
        }
    }
    index.rewind(0);
    let scores = index.scores(&history, window.past);
    let mut order: Vec<i32> = (0..scores.len() as i32).collect();
    order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
    order[GROUPS].to_le_bytes()
}

/// The router logits of one row.
fn experts_of(model: &mut Model<'_>, mtp: &Mtp, x: &[u16]) -> Result<Vec<u16>> {
    let x = model.stream.clone_htod(x)?;
    Ok(experts(model, mtp, &x)?.1)
}

fn run(
    model: &mut Model<'_>,
    mtp: &mut Mtp,
    root: &Path,
    tol: &Value,
    format: &'static KvFormat,
) -> Result<Vec<String>> {
    // Every run in BF16 leaves its attention there, and those in other formats read it.
    run_with(model, mtp, root, tol, format, None)
}

fn run_with(
    model: &mut Model<'_>,
    mtp: &mut Mtp,
    root: &Path,
    tol: &Value,
    format: &'static KvFormat,
    arbiter: Option<&Path>,
) -> Result<Vec<String>> {
    let tol: ToleranceFile = serde_json::from_value(tol.clone())?;
    let cases = recording::read(&root.join("answers"), None)?;
    let options = Options {
        format,
        case: None,
        arbiter,
        attention: Some(&root.join("attention")),
    };
    if let Some(dir) = arbiter {
        arbiter::check(dir, &cases)?;
    }
    judge(model, mtp, cases, &tol, &options, &mut Summary::default())
}

/// The answers of an arbiter that agrees with the recording in `root`.
fn arbitrate(index: &mut HostIndex, root: &Path, dir: &Path) -> Result<()> {
    let cases = recording::read(&root.join("answers"), None)?;
    let (mut calls, mut rows) = (0, 0);
    for case in &cases {
        fs::create_dir_all(dir.join(&case.name))?;
        index.rewind(0);
        let mut history = Vec::new();
        for call in case.calls() {
            let v = Reader::open(call)?.values()?;
            if call.step == 1 {
                history.extend_from_slice(&v.attn_in);
            }
            let merged = cpu::merged(&v.routed, &v.shared, &v.gate, H);
            let scores = |first: usize| {
                let rows = call.past + first..call.past + call.settled;
                let width = (call.past + call.settled) / 4;
                let row = |at| {
                    let mut scores = index.scores(&history, at);
                    scores.resize(width, 0.);
                    scores
                };
                rows.flat_map(row).collect()
            };
            let items = arbiter::written(call, &v, &merged, scores);
            let name = format!("call-{:05}.safetensors", call.n);
            save(&dir.join(&case.name).join(name), items);
            (calls, rows) = (calls + 1, rows + call.settled);
        }
    }
    let names: Vec<_> = cases.iter().map(|c| &c.name).collect();
    let run = json!({"device": "made up", "variant": "", "torch": "", "cases": names,
        "calls": calls, "rows": rows, "over_budget": 0});
    Ok(fs::write(dir.join("arbiter.json"), run.to_string())?)
}

#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn full_scale_mtp_replay_accepts_a_recording_and_names_damage() -> Result<()> {
    let name = format!("rllm-replay-mtp-{}", std::process::id());
    let root = TempDir(std::env::temp_dir().join(name));
    fs::create_dir(&root.0)?;
    let root = &root.0;
    Fixture::new()?.with(1, CAPACITY, CAPACITY, |model| {
        let mut experts = None;
        let mtp = &mut made_up(model, &mut experts, &BF16)?;
        let started = Instant::now();
        record(model, mtp, root, &PLANS, false)?;
        println!("recorded in {:.1} s", started.elapsed().as_secs_f64());

        println!("=== undamaged");
        let started = Instant::now();
        let tol = tolerance();
        let findings = run(model, mtp, root, &tol, &BF16)?;
        println!("judged in {:.1} s", started.elapsed().as_secs_f64());
        assert_eq!(findings, Vec::<String>::new());

        let cases = recording::read(&root.join("answers"), None)?;
        let [short, _, long] = &cases[..] else {
            panic!("three cases");
        };
        // A row that could have taken the ninth expert, with the output of having done so.
        let mut exchanged = None;
        for call in short.rounds.iter().map(|round| &round[0]) {
            let x = Reader::open(call)?.bf16("mlp_in")?;
            for (row, x) in x.as_chunks::<H>().0.iter().enumerate() {
                let logits = experts_of(model, mtp, x)?;
                if call.settled <= ROWS && (0.03..=0.25).contains(&router_gap(&logits)) {
                    let out = model.decoder.with_the_ninth(x, &mtp.weights.layer)?;
                    exchanged = Some((call, row, out));
                }
            }
        }
        let (tied, row, out) = exchanged.expect("a near tie of the router");
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let damage = Damage::row(tied.file.clone(), "mlp_routed", row, |row| {
            row.copy_from_slice(&bytes);
        });
        println!("=== the ninth expert at a near tie");
        let findings = run(model, mtp, root, &tol, &BF16)?;
        drop(damage);
        // The outputs after it are still those of the eighth.
        assert!(findings.iter().all(|f| f.starts_with("combine (rows): ")));

        let mut index = HostIndex::new(&model.attention, &mtp.weights.attention)?;
        // Damages one thing, and expects a finding, or an error, that begins like `wanted`.
        let mut refuse = |what: &str, tol: &Value, damage: Option<Damage>, wanted: &str| {
            println!("=== {what}");
            let found = match run(model, mtp, root, tol, &BF16) {
                Ok(findings) => findings,
                Err(e) => {
                    println!("ERROR {e}");
                    vec![e.to_string()]
                }
            };
            drop(damage);
            assert!(
                found.iter().any(|f| f.contains(wanted)),
                "{what}: expected {wanted:?} among {found:?}"
            );
        };
        // Doubles every BF16 value of a row by its exponent.
        let twice = |row: &mut [u8]| {
            for v in row.as_chunks_mut().0 {
                *v = (u16::from_le_bytes(*v) + 0x80).to_le_bytes();
            }
        };

        let window = &short.rounds[4][0];
        let wanted = format!("attention (rows): {} row 1", window.name());
        let damage = Damage::row(window.file.clone(), "attn_out", 1, twice);
        refuse("one attn_out row of a window", &tol, Some(damage), &wanted);
        let chunk = &long.chunks[0];
        let wanted = format!("attention (chunk): {} row 1500", chunk.name());
        let damage = Damage::row(chunk.file.clone(), "attn_out", 1500, twice);
        refuse("one attn_out row of a chunk", &tol, Some(damage), &wanted);

        let prompt = &short.rounds[0][0];
        let wanted = format!("selection (chunk): {} row 30", prompt.name());
        let damage = Damage::row(prompt.file.clone(), "topk_indices", 30, |row| {
            row[..4].copy_from_slice(&0i32.to_le_bytes());
        });
        refuse("one group twice", &tol, Some(damage), &wanted);
        // Beyond the budget: the group at the cut gives way to the next one, which is allowed, but not
        // in so many of the rows.
        let window = &long.rounds[1][0];
        let damage = Damage::row(window.file.clone(), "topk_indices", 0, |row| {
            row[511 * 4..].copy_from_slice(&next_group(window, long, &mut index));
        });
        let wanted = "selection: 1 of 23 rows over the budget";
        refuse("a near tie of the selection", &tol, Some(damage), wanted);
        // One of the best groups gives way to one that was dropped.
        let window = &long.rounds[1][0];
        let wanted = format!("selection (rows): {} row 2", window.name());
        let damage = Damage::row(window.file.clone(), "topk_indices", 2, |row| {
            let ids = row.as_chunks_mut().0;
            let kept: Vec<_> = ids.iter().map(|&b| i32::from_le_bytes(b)).collect();
            let dropped = (0..).find(|g| !kept.contains(g)).unwrap();
            ids[0] = i32::to_le_bytes(dropped);
        });
        refuse("one group beyond the budget", &tol, Some(damage), &wanted);

        let lines = |case: &str| root.join("answers").join(case).join("calls.jsonl");
        // Another sampled row for the call with `n`.
        let resample = |case: &str, call: &Call, row: usize| {
            Damage::new(lines(case), |bytes| {
                let text = String::from_utf8(std::mem::take(bytes)).unwrap();
                let change = |line: &str| {
                    let mut line: Value = serde_json::from_str(line).unwrap();
                    if line["n"] == call.n {
                        line["sampled_row"] = json!(row);
                    }
                    line.to_string() + "\n"
                };
                *bytes = text.lines().map(change).collect::<String>().into_bytes();
            })
        };
        let window = &short.rounds[4][0];
        assert_eq!(window.settled, 4);
        let damage = resample("short", window, 2);
        refuse(
            "a sampled row too early",
            &tol,
            Some(damage),
            "recording: short call",
        );
        let window = &short.rounds[3][0];
        assert_eq!(window.settled, 1);
        let damage = resample("short", window, 1);
        refuse(
            "a rejected row counted as settled",
            &tol,
            Some(damage),
            "recording: short call",
        );
        // The logits of another row than the one that went on.
        let window = &short.rounds[5][0];
        let damage = Damage::row(window.file.clone(), "logits", 0, |row| {
            let other = place(&short.rounds[6][0].file, "logits", 0);
            row.copy_from_slice(&fs::read(&short.rounds[6][0].file).unwrap()[other]);
        });
        let wanted = format!("lm_head (rows): {} row 1", window.name());
        refuse("the logits of another row", &tol, Some(damage), &wanted);
        // What a rejected row fed to the attention, kept at its position in the next window.
        let (window, next) = (&short.rounds[3][0], &short.rounds[4][0]);
        let rejected = place(&window.file, "attn_in", 1);
        let rejected = fs::read(&window.file)?[rejected].to_vec();
        let kept = |row: &mut [u8]| row.copy_from_slice(&rejected);
        let damage = Damage::row(next.file.clone(), "attn_in", 0, kept);
        let wanted = format!("attention (rows): {} row 0", next.name());
        refuse("a rejected row kept", &tol, Some(damage), &wanted);

        let rename = |bytes: &mut Vec<u8>| {
            let at = bytes.windows(12).position(|w| w == b"\"mlp_shared\"");
            bytes[at.unwrap() + 10] = b'x';
        };
        let damage = Damage::new(short.rounds[2][1].file.clone(), rename);
        let wanted = format!("{}: ", short.rounds[2][1].name());
        refuse("a missing tensor", &tol, Some(damage), &wanted);

        let mut none = tol.clone();
        none["blocks"]["self_attn.out"]["limit"] = Value::Null;
        refuse("a missing limit", &none, None, "no limit for self_attn.out");
        let mut none = tol.clone();
        none["blocks"]["self_attn.selection"] = Value::Null;
        none["blocks"]
            .as_object_mut()
            .unwrap()
            .remove("self_attn.selection");
        refuse(
            "no limit of the selection",
            &none,
            None,
            "no limit for self_attn.selection",
        );
        let mut tight = tol.clone();
        tight["blocks"]["final_mixer.out"]["limit"]["rel_l2"] = json!(0.);
        refuse("a limit of zero", &tight, None, "final_mixer (rows): ");

        for (tensor, block) in [
            ("embedding", "embedding: "),
            ("fc_hidden", "fuse (rows): "),
            ("mlp_in", "mix_experts (rows): "),
            ("mlp_shared", "experts (rows): "),
            ("multi_out", "combine (rows): "),
            ("single_out", "final_mixer (rows): "),
        ] {
            let call = &short.rounds[6][0];
            let damage = Damage::row(call.file.clone(), tensor, call.settled - 1, twice);
            refuse(&format!("one row of {tensor}"), &tol, Some(damage), block);
        }
        let gone = root.join("gone");
        fs::rename(root.join("answers/one_token"), &gone)?;
        refuse("a case is not there", &tol, None, "recording: one_token");
        fs::rename(&gone, root.join("answers/one_token"))?;

        arbiter_judges(model, mtp, &mut index, root)?;

        println!("=== rounded as the fused kernels of vLLM");
        let other = root.join("fused");
        fs::create_dir(&other)?;
        record(model, mtp, &other, &PLANS[..1], true)?;
        let findings = run(model, mtp, &other, &tol, &BF16)?;
        assert!(!findings.is_empty());
        assert!(
            findings
                .iter()
                .all(|f| f.starts_with("final_mixer (rows): "))
        );

        println!("=== more than 1,024 groups");
        let longer = root.join("longer");
        fs::create_dir(&longer)?;
        record(model, mtp, &longer, &[LONGER], false)?;
        let findings = run(model, mtp, &longer, &tol, &BF16)?;
        // One step of BF16 in the final mixer may be beyond its limit, see `made_up`.
        let rows = findings.iter().filter(|f| f.contains("(rows)"));
        let rows = rows.filter(|f| !f.starts_with("final_mixer"));
        assert_eq!(rows.collect::<Vec<_>>(), Vec::<&String>::new());

        println!("=== whole again");
        assert!(run(model, mtp, root, &tol, &BF16)?.is_empty());
        Ok(())
    })?;
    // The same answers with keys and values in FP8, held to the limit of that format, and in FP4,
    // which has none: its attention is printed, and the blocks after it start from the recording.
    for format in [&FP8, &FP4] {
        Fixture::new()?.with_kv(format, 1, CAPACITY, CAPACITY, |model| {
            println!("=== undamaged, KV in {format}");
            let mut experts = None;
            let mtp = &mut made_up(model, &mut experts, format)?;
            let findings = run(model, mtp, root, &tolerance(), format)?;
            assert_eq!(findings, Vec::<String>::new());
            Ok(())
        })?;
    }
    Ok(())
}

/// The arbiter in place of vLLM: what is damaged on one side must be laid to that side.
fn arbiter_judges(
    model: &mut Model<'_>,
    mtp: &mut Mtp,
    index: &mut HostIndex,
    root: &Path,
) -> Result<()> {
    let dir = &root.join("arbiter");
    arbitrate(index, root, dir)?;
    let cases = recording::read(&root.join("answers"), None)?;
    let (short, long) = (&cases[0], &cases[2]);
    let tol = tolerance();
    let answer = |call: &Call| {
        let name = format!("call-{:05}.safetensors", call.n);
        dir.join(&call.case).join(name)
    };
    let mut judged = |what: &str, damage: Vec<Damage>| {
        println!("=== arbiter: {what}");
        let found = run_with(model, mtp, root, &tol, &BF16, Some(dir));
        drop(damage);
        match found {
            Ok(findings) => findings,
            Err(e) => {
                println!("ERROR {e}");
                vec![e.to_string()]
            }
        }
    };
    assert_eq!(judged("undamaged", Vec::new()), Vec::<String>::new());
    let twice = |row: &mut [u8]| {
        for v in row.as_chunks_mut().0 {
            *v = (u16::from_le_bytes(*v) + 0x80).to_le_bytes();
        }
    };
    // Whether every finding, and at least one, begins with `wanted`.
    let only = |what: &str, found: &[String], wanted: &str| {
        assert!(
            !found.is_empty() && found.iter().all(|f| f.starts_with(wanted)),
            "{what}: expected only {wanted:?} among {found:?}"
        );
    };

    // vLLM is off, the reference is not: rllm holds, but for the blocks that read the damaged value.
    let window = &short.rounds[4][0];
    let row = window.settled - 1;
    let damage = Damage::row(window.file.clone(), "mlp_routed", row, twice);
    let found = judged("vLLM has another routed expert", vec![damage]);
    assert!(!found.iter().any(|f| f.starts_with("experts")), "{found:?}");
    let damage = Damage::row(window.file.clone(), "single_out", row, twice);
    let found = judged("vLLM has another final mixer", vec![damage]);
    // `lm_head` reads the recorded row.
    assert!(!found.iter().any(|f| f.starts_with("final_mixer")));
    // The first row of the later windows has the next group in place of that at the cut. The sampled
    // row stays, because steps 2 and 3 read its selection.
    let mut swap = |file: &dyn Fn(&Call) -> PathBuf, tensor: &str| -> Vec<Damage> {
        let windows = long.rounds[1..].iter().map(|round| &round[0]);
        let windows = windows.filter(|window| window.settled > 1);
        let damage = windows.map(|window| {
            let next = next_group(window, long, index);
            Damage::row(file(window), tensor, 0, |row| {
                row[511 * 4..].copy_from_slice(&next);
            })
        });
        damage.collect()
    };
    let damage = swap(&|call| call.file.clone(), "topk_indices");
    let found = judged("vLLM chose other groups", damage);
    assert_eq!(found, Vec::<String>::new());

    // The reference is off: only the block in question is found, against the arbiter.
    let damage = Damage::row(answer(window), "mlp_out", row, twice);
    let found = judged("another sum of the experts", vec![damage]);
    only("mlp_out", &found, "experts (rows): MISSED short call");
    let chunk = &long.chunks[0];
    let damage = Damage::row(answer(chunk), "mlp_out", 1500, twice);
    let found = judged("another sum in a chunk", vec![damage]);
    let wanted = format!("experts (chunk): MISSED {} row 1500", chunk.name());
    only("mlp_out", &found, &wanted);
    let damage = Damage::row(answer(window), "single_out", 0, twice);
    let found = judged("another final mixer", vec![damage]);
    only("single_out", &found, "final_mixer (rows): short call");
    let damage = swap(&answer, "groups");
    let found = judged("other groups at the cut", damage);
    only("groups", &found, "selection");
    let wanted = "selection: 6 of 23 rows over the budget";
    assert!(found.iter().any(|f| f.starts_with(wanted)), "{found:?}");
    let far = &long.rounds[1][0];
    let damage = Damage::row(answer(far), "groups", 2, |row| {
        let ids = row.as_chunks_mut().0;
        let kept: Vec<_> = ids.iter().map(|&b| i32::from_le_bytes(b)).collect();
        let dropped = (0..).find(|g| !kept.contains(g)).unwrap();
        ids[0] = i32::to_le_bytes(dropped);
    });
    let found = judged("one of the best groups", vec![damage]);
    let wanted = format!("selection (rows): {} row 2", far.name());
    assert!(found.iter().any(|f| f.starts_with(&wanted)), "{found:?}");

    // Answers to something else, or not whole.
    let damage = Damage::row(answer(window), "stamps", 0, |row| row[0] ^= 1);
    let found = judged("answers to another input", vec![damage]);
    let wanted = "the arbiter read another attn_in in row 0";
    assert!(found.iter().any(|f| f.contains(wanted)), "{found:?}");
    let file = answer(chunk);
    let kept = root.join("kept");
    fs::rename(&file, &kept)?;
    let found = judged("a missing answer", Vec::new());
    fs::rename(&kept, &file)?;
    assert!(
        found.iter().any(|f| f.contains("arbiter: long call")),
        "{found:?}"
    );
    let damage = Damage::new(dir.join("arbiter.json"), |bytes| {
        let text = String::from_utf8(std::mem::take(bytes)).unwrap();
        *bytes = text.replace("one_token", "two_token").into_bytes();
    });
    let found = judged("a case without answers", vec![damage]);
    assert!(found[0].contains("no answers for this case"), "{found:?}");
    Ok(())
}

/// Everything that the program takes, in the directory `RLLM_MTP_DUMP`: a checkpoint of the real
/// shape, whose layers are zeros but for the made-up MTP layer, its manifest, a recording and the
/// limits. Then the program judges it as it will the real one:
/// `rllm-replay-mtp DIR/ckpt DIR/manifest DIR/raw/answers DIR/tolerance.json`.
#[test]
#[ignore = "requires RLLM_MTP_DUMP, 45 GB of disk there, and CUDA with 9 GB free"]
fn full_scale_mtp_dump_for_the_program() -> Result<()> {
    let root = PathBuf::from(std::env::var("RLLM_MTP_DUMP").expect("RLLM_MTP_DUMP"));
    for part in ["ckpt", "raw"] {
        fs::create_dir_all(root.join(part))?;
    }
    let mut made: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    Fixture::new()?.with(1, CAPACITY, CAPACITY, |model| {
        let mut experts = None;
        let mtp = made_up(model, &mut experts, &BF16)?;
        let plans = [&PLANS[..], &[LONGER]].concat();
        record(model, &mtp, &root.join("raw"), &plans, false)?;
        let s = &model.stream;
        let bytes = |w: &Weight<u16>| -> Result<Vec<u8>> {
            let host = s.clone_dtoh(&**w)?;
            Ok(host.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        let layer = &mtp.weights.layer;
        let mut bf16 = vec![
            ("model.language_model.embed_tokens".to_owned(), &model.embed),
            ("lm_head".into(), &Head::of(&model.head)?.lm_head),
            ("mtp.fc_embedding".into(), &mtp.weights.fc[0]),
            ("mtp.fc_hidden".into(), &mtp.weights.fc[1]),
            ("mtp.pre_fc_norm_embedding".into(), &mtp.weights.norms[0]),
            ("mtp.pre_fc_norm_hidden".into(), &mtp.weights.norms[1]),
        ];
        let mixer = ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"];
        for (name, w) in mixer.iter().zip(&mtp.weights.mixer) {
            bf16.push((format!("mtp.hyper_connection_mixer.{name}"), w));
        }
        for (name, w) in mtp.weights.attention.named() {
            bf16.push((format!("mtp.layers.0.self_attn.{name}"), w));
        }
        for (name, w) in layer.named() {
            bf16.push((format!("mtp.layers.0.{name}"), w));
        }
        for (name, w) in bf16 {
            made.insert(format!("{name}.weight"), bytes(w)?);
        }
        for (name, weight, scales) in layer.named_experts(s)? {
            let name = format!("mtp.layers.0.{name}.weight");
            made.insert(format!("{name}_scale_inv"), scales);
            made.insert(name, weight);
        }
        Ok(())
    })?;
    fs::write(root.join("tolerance.json"), tolerance().to_string())?;
    checkpoint(&root, made)
}

/// The checkpoint of [`full_scale_mtp_dump_for_the_program`] with the tensors `made`, zeros elsewhere.
fn checkpoint(root: &Path, mut made: BTreeMap<String, Vec<u8>>) -> Result<()> {
    use rllm_checkpoint::{
        manifest::{Identity, Manifest, sha256},
        qwen4::Config,
        safetensors::tensor_bytes,
    };
    use std::io::{Seek, SeekFrom, Write};
    let dir = root.join("ckpt");
    let source = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
    );
    let mut config: Value = serde_json::from_slice(&fs::read(source)?)?;
    let text = &mut config["text_config"];
    text["indexer_budget"] = json!(2048);
    text["output_gate_type"] = json!("sigmoid");
    text["hidden_act"] = json!("silu");
    text["rms_norm_eps"] = json!(1e-6);
    text["rope_parameters"]["rope_theta"] = json!(1e7);
    // The rest is what Transformers asks for, see `mtp_arbiter.py`.
    text["eos_token_id"] = json!(248_046);
    fs::write(dir.join("config.json"), config.to_string())?;
    let parsed = Config::parse(config.to_string().as_bytes())?;
    // 16 hash heads of 32 rows, in 128 parts.
    let words = |v: Vec<i64>| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let table = parsed.ple_prefix();
    for (name, values) in [
        ("layer_multipliers", vec![3, 5, 7]),
        ("ngram_heads_vocab_sizes", vec![32; 16]),
        ("ngram_heads_offsets", (0..16).map(|i| i * 32).collect()),
    ] {
        made.insert(format!("{table}{name}"), words(values));
    }
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for t in parsed.text_tensors(4) {
        let bytes = tensor_bytes(t.dtype, &t.shape).unwrap();
        let entry = (t.name.clone(), json!(t.dtype), json!(t.shape), bytes);
        let far = t.layer.is_some_and(|layer| layer > 1);
        if far { &mut second } else { &mut first }.push(entry);
    }
    for t in parsed.mtp_tensors() {
        let bytes = tensor_bytes(t.dtype, &t.shape).unwrap();
        assert_eq!(made[&t.name].len() as u64, bytes, "{}", t.name);
        first.push((t.name, json!(t.dtype), json!(t.shape), bytes));
    }
    let (mut index, mut total, mut files) = (BTreeMap::new(), 0, BTreeMap::new());
    for (file, tensors) in [
        ("model-0.safetensors", first),
        ("model-1.safetensors", second),
    ] {
        let (mut header, mut at) = (serde_json::Map::new(), 0);
        let mut places = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let entry = json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]});
            header.insert(name.clone(), entry);
            index.insert(name.clone(), file);
            places.push((name, at));
            at += bytes;
        }
        let header = serde_json::to_vec(&header)?;
        let start = 8 + header.len() as u64;
        let mut out = fs::File::create(dir.join(file))?;
        out.set_len(start + at)?;
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(&header)?;
        for (name, at) in places {
            if let Some(bytes) = made.get(&name) {
                out.seek(SeekFrom::Start(start + at))?;
                out.write_all(bytes)?;
            }
        }
        total += at;
        files.insert(
            file,
            json!({"size": start + at, "sha256": "", "revision": "made up"}),
        );
    }
    let index = json!({"metadata": {"total_size": total}, "weight_map": index});
    fs::write(dir.join("model.safetensors.index.json"), index.to_string())?;
    for file in ["config.json", "model.safetensors.index.json"] {
        let path = dir.join(file);
        let size = fs::metadata(&path)?.len();
        files.insert(
            file,
            json!({"size": size, "sha256": sha256(&path)?, "revision": "made up"}),
        );
    }
    let lock = root.join("source.json");
    fs::write(
        &lock,
        json!({"repo": "made up", "files": files}).to_string(),
    )?;
    let identity = Identity {
        source_lock: Some(&lock),
        hash_shards: false,
    };
    let (config, manifest) = Manifest::read(&dir, identity)?;
    let limits = Limits {
        batch: 1,
        max_input_tokens: 128,
        max_new_tokens: 2,
    };
    let topology = rllm_pool::TopologyProfile::reference_blackwell_48_16_64();
    let out = root.join("manifest");
    rllm_checkpoint::report::write(&out, &config, &manifest, limits, &topology)?;
    Ok(())
}

/// The real recording without its values: `RLLM_MTP_HEADS` names a directory with `cases.json`
/// and `answers`, whose call files end after the header.
#[test]
#[ignore = "requires RLLM_MTP_HEADS"]
fn full_scale_mtp_calls_of_2026_12_21_are_read() -> Result<()> {
    let root = std::env::var("RLLM_MTP_HEADS").expect("RLLM_MTP_HEADS");
    let answers = Path::new(&root).join("answers");
    let cases = recording::read(&answers, None)?;
    let rounds: usize = cases.iter().map(|c| c.rounds.len()).sum();
    // The first round of a case belongs to its prompt.
    let after_prompts = rounds - cases.len();
    let mut settled = [0usize; 5];
    for round in cases.iter().flat_map(|c| &c.rounds[1..]) {
        settled[round[0].settled] += 1;
    }
    // Tokens of sampled step 1 calls that the prompt or the answer names.
    let mut named = 0;
    for case in &cases {
        let reply = fs::read(answers.join(&case.name).join("reply.json"))?;
        let reply: Value = serde_json::from_slice(&reply)?;
        let reply = reply["choices"][0]["token_ids"].as_array().unwrap();
        let tokens = case.rounds[0][0].past + case.rounds[0][0].settled + reply.len();
        for round in &case.rounds {
            let (first, prompt) = (&round[0], tokens - reply.len());
            for (i, &id) in first.ids.iter().enumerate() {
                let at = first.past + i + 1;
                named += usize::from(at < tokens);
                if (prompt..tokens).contains(&at) {
                    assert_eq!(reply[at - prompt], id, "{} at {at}", first.name());
                }
            }
        }
    }
    let mut files = 0;
    for call in cases.iter().flat_map(Case::calls) {
        let bytes = fs::read(&call.file)?;
        let (size, rest) = bytes.split_at(8);
        let size = u64::from_le_bytes(size.try_into().unwrap()) as usize;
        let header: BTreeMap<String, Value> = serde_json::from_slice(&rest[..size])?;
        for (name, dtype, shape) in tensors(call.rows, call.sampled) {
            let dtype = match dtype {
                SavedDtype::Bf16 => "BF16",
                SavedDtype::I32 => "I32",
                SavedDtype::I64 => "I64",
                other => panic!("{other:?}"),
            };
            let entry = &header[name];
            assert_eq!(entry["dtype"], dtype, "{} {name}", call.name());
            assert_eq!(entry["shape"], json!(shape), "{} {name}", call.name());
        }
        files += 1;
    }
    println!(
        "cases={} rounds={rounds} after_prompts={after_prompts} settled_rows={settled:?} \
         named_tokens={named} files={files} rows={} last_position={}",
        cases.len(),
        rows_of(&cases),
        cases.iter().map(Case::end).max().unwrap()
    );
    assert_eq!((cases.len(), after_prompts), (15, 315));
    assert_eq!(settled[1..], [120, 69, 32, 94]);
    assert_eq!(named, 9_198);
    Ok(())
}

#[test]
fn the_two_ways_of_the_fusion_differ_by_their_rounding_alone() {
    let mut random = Random(7);
    let mut weights = |n: usize| cpu::widen(&random.values(n));
    let fuse = cpu::Fuse {
        norms: [weights(64), weights(256)],
        fc: [weights(64 * 64), weights(64 * 64)],
        hidden: 64,
        eps: 1e-6,
    };
    let (e, h) = (random.values(3 * 64), random.values(3 * 256));
    let (stepwise, once) = (fuse.stepwise(&e, &h), fuse.once(&e, &h));
    let d = diff_bf16(&once, &stepwise).unwrap();
    assert!(d.rel_l2 > 0. && d.rel_l2 < 0.01, "{d:?}");
    // By hand for the last value: the hidden norm runs over all branches at once.
    let norm = |x: &[u16], w: &[f32]| -> Vec<f64> {
        let x: Vec<f64> = x.iter().map(|&v| bf16_to_f32(v).into()).collect();
        let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let scale = 1. / (mean + 1e-6).sqrt();
        let pairs = x.iter().zip(w);
        pairs
            .map(|(x, &w)| x * scale * (1. + f64::from(w)))
            .collect()
    };
    let (e, h) = (
        norm(&e[2 * 64..], &fuse.norms[0]),
        norm(&h[2 * 256..], &fuse.norms[1]),
    );
    let product = |x: &[f64], w: &[f32]| -> f64 {
        let pairs = x.iter().zip(&w[63 * 64..]);
        pairs.map(|(x, &w)| x * f64::from(w)).sum()
    };
    let want = product(&e, &fuse.fc[0]) + product(&h[3 * 64..], &fuse.fc[1]);
    let got = f64::from(bf16_to_f32(*once.last().unwrap()));
    assert!((got - want).abs() <= want.abs() / 128., "{got} {want}");
}
