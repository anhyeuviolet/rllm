//! The calls of vLLM's MTP layer, as a hook in vLLM wrote them.
//!
//! A case is a prompt and its rounds. The prompt arrives in calls of up to 2,048 rows, of which
//! the last one is sampled. A round is a sampled call of step 1 and one call each of steps 2 and
//! 3, with one row. The first round of a case begins with the end of the prompt, a later one with
//! a window of four rows. Rows after the sampled one were rejected, and nothing here reads them.
use crate::{Result, RuntimeError};
use rllm_checkpoint::{
    fp8::bf16_to_f32,
    safetensors::{SavedDtype, SavedTensors},
};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub(super) const H: usize = 2048;
pub(super) const WIDTH: usize = 4 * H;
pub(super) const VOCAB: usize = 248_320;
/// Groups that a selection holds.
pub(super) const GROUPS: usize = 512;
/// Rows of a prompt in one call.
const CHUNK: usize = 2048;
/// Rounds without which a case says too little, as the hook had it.
const LEAST_ROUNDS: usize = 8;

fn bad(at: &str, why: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::Verification(format!("recording: {at}: {why}"))
}

/// A line of `calls.jsonl`.
#[derive(Debug, Clone, Deserialize)]
struct Line {
    n: usize,
    skip_topk: bool,
    rows: usize,
    positions: Vec<i64>,
    sampled: bool,
    sampled_row: Option<usize>,
    input_ids: Vec<i64>,
}

/// A call without its rejected rows.
#[derive(Debug, Clone)]
pub(super) struct Call {
    pub case: String,
    pub n: usize,
    /// Which prediction of its round, from 1 on. A prompt call that is not sampled counts as 1.
    pub step: usize,
    /// Rows in the file.
    pub rows: usize,
    /// Rows that count, from the first on. The last of them is the sampled one, if any is.
    pub settled: usize,
    pub sampled: bool,
    /// Position of the first row.
    pub past: usize,
    /// The token after each position.
    pub ids: Vec<u32>,
    pub file: PathBuf,
}

impl Call {
    pub fn name(&self) -> String {
        format!("{} call {}", self.case, self.n)
    }
}

/// The calls of steps 1, 2 and 3.
pub(super) type Round = [Call; 3];

pub(super) struct Case {
    pub name: String,
    /// The calls of the prompt before the sampled one.
    pub chunks: Vec<Call>,
    pub rounds: Vec<Round>,
}

impl Case {
    pub fn calls(&self) -> impl Iterator<Item = &Call> {
        self.chunks.iter().chain(self.rounds.iter().flatten())
    }
    /// One past the last position that a call reaches.
    pub fn end(&self) -> usize {
        let last = self.calls().map(|c| c.past + c.settled);
        last.max().unwrap_or(0)
    }
}

/// The cases in the order of `cases.json`, which lies beside `answers`. Every one of them must be
/// there, whole and consistent with itself. With `only`, the one of that name.
pub(super) fn read(answers: &Path, only: Option<&str>) -> Result<Vec<Case>> {
    let failed = answers.join("FAILED");
    if failed.exists() {
        return Err(bad("FAILED", fs::read_to_string(failed)?.trim()));
    }
    #[derive(Deserialize)]
    struct Prompt {
        name: String,
        ids: Vec<i64>,
    }
    let list = answers.parent().unwrap_or(answers).join("cases.json");
    let bytes = fs::read(&list).map_err(|e| bad(&list.display().to_string(), e))?;
    let prompts: Vec<Prompt> = serde_json::from_slice(&bytes)?;
    let mut cases = Vec::new();
    for prompt in prompts {
        if only.is_none_or(|name| name == prompt.name) {
            let folder = answers.join(&prompt.name);
            cases.push(read_case(&prompt.name, &prompt.ids, &folder)?);
        }
    }
    if cases.is_empty() {
        let what = only.map_or("no cases".into(), |name| format!("no case {name:?}"));
        return Err(bad("cases.json", what));
    }
    Ok(cases)
}

fn read_case(name: &str, prompt: &[i64], folder: &Path) -> Result<Case> {
    let list = folder.join("calls.jsonl");
    let text = fs::read_to_string(&list).map_err(|e| bad(name, e))?;
    let lines = text.lines().filter(|l| !l.trim().is_empty());
    let mut lines = lines
        .map(|l| serde_json::from_str(l).map_err(|e| bad(name, e)))
        .collect::<Result<Vec<Line>>>()?;
    // vLLM may have queued one more step when the answer ended. Its positions mean nothing.
    if lines.last().is_some_and(|l| !l.skip_topk && !l.sampled) {
        lines.pop();
    }
    let ids = |line: &Line, n: usize| -> Result<Vec<u32>> {
        let ids = line.input_ids[..n].iter().map(|&id| {
            let known = usize::try_from(id).is_ok_and(|id| id < VOCAB);
            known.then_some(id as u32)
        });
        ids.collect::<Option<_>>().ok_or_else(|| {
            bad(
                &format!("{name} call {}", line.n),
                "id outside the vocabulary",
            )
        })
    };
    // The line as a call whose first row has to be at `past`.
    let call = |line: &Line, step: usize, past: usize| -> Result<Call> {
        let at = format!("{name} call {}", line.n);
        if line.positions.len() != line.rows || line.input_ids.len() != line.rows {
            return Err(bad(&at, "positions, ids and rows differ in number"));
        }
        let settled = match (line.sampled, line.sampled_row) {
            (true, Some(row)) if row < line.rows => row + 1,
            (false, None) => line.rows,
            other => return Err(bad(&at, format!("sampled row {other:?}"))),
        };
        for (i, &position) in line.positions[..settled].iter().enumerate() {
            if position != (past + i) as i64 {
                let why = format!("row {i} is at position {position}, expected {}", past + i);
                return Err(bad(&at, why));
            }
        }
        Ok(Call {
            case: name.into(),
            n: line.n,
            step,
            rows: line.rows,
            settled,
            sampled: line.sampled,
            past,
            ids: ids(line, settled)?,
            file: folder.join(format!("call-{:05}.safetensors", line.n)),
        })
    };
    let (mut chunks, mut rounds): (Vec<Call>, Vec<Round>) = (Vec::new(), Vec::new());
    let (mut past, mut rest) = (0, &lines[..]);
    while let Some((first, after)) = rest.split_first() {
        let at = format!("{name} call {}", first.n);
        if first.skip_topk {
            return Err(bad(&at, "a later step without a step 1"));
        }
        let one = call(first, 1, past)?;
        if !first.sampled {
            if !rounds.is_empty() || first.rows != CHUNK || past + CHUNK >= prompt.len() {
                return Err(bad(&at, "not sampled, and no whole chunk of the prompt"));
            }
            past += CHUNK;
            chunks.push(one);
            rest = after;
            continue;
        }
        past += one.settled;
        if rounds.is_empty() && past != prompt.len() {
            let why = format!("{past} rows for a prompt of {} tokens", prompt.len());
            return Err(bad(&at, why));
        }
        let [second, third, after @ ..] = after else {
            return Err(bad(&at, "the round has fewer than three steps"));
        };
        if !(second.skip_topk && third.skip_topk && second.sampled && third.sampled)
            || (second.rows, third.rows) != (1, 1)
        {
            return Err(bad(&at, "steps 2 and 3 are not one sampled row each"));
        }
        let round = [one, call(second, 2, past)?, call(third, 3, past + 1)?];
        // An accepted prediction comes back as the token of the window, a rejected one does not.
        if let Some([_, two, three]) = rounds.last() {
            let (settled, ids) = (round[0].settled, &round[0].ids);
            for (i, drafted) in [two.ids[0], three.ids[0]].into_iter().enumerate() {
                if i < settled && (ids[i] == drafted) != (i + 1 < settled) {
                    let why = format!("row {i} has token {}, drafted was {drafted}", ids[i]);
                    return Err(bad(&at, why));
                }
            }
        }
        rounds.push(round);
        rest = after;
    }
    if rounds.len() < LEAST_ROUNDS {
        return Err(bad(name, format!("only {} whole rounds", rounds.len())));
    }
    let case = Case {
        name: name.into(),
        chunks,
        rounds,
    };
    // The tokens of the prompt, one place on.
    let seen = case.calls().flat_map(|c| &c.ids);
    if !seen
        .zip(&prompt[1..])
        .all(|(&id, &want)| i64::from(id) == want)
    {
        return Err(bad(name, "the ids are not those of the prompt"));
    }
    Ok(case)
}

/// What a call must hold, by name, with the shape for its `rows`.
pub(super) fn tensors(rows: usize, sampled: bool) -> Vec<(&'static str, SavedDtype, Vec<u64>)> {
    use SavedDtype::{Bf16, I32, I64};
    let n = rows as u64;
    let row = |name, width: usize| (name, Bf16, vec![n, width as u64]);
    let mut all = vec![
        ("input_ids", I32, vec![n]),
        ("positions", I64, vec![n]),
        ("topk_positions", I64, vec![n]),
        ("topk_indices", I32, vec![n, GROUPS as u64]),
        ("fc_hidden", Bf16, vec![n, 4, H as u64]),
        row("hidden_states", WIDTH),
        row("embedding", H),
        row("fc_embedding", H),
        row("attn_in", H),
        row("attn_out", H),
        row("mlp_in", H),
        row("mlp_routed", H),
        row("mlp_shared", H),
        row("mlp_shared_gate", 1),
        row("multi_out", WIDTH),
        row("single_out", H),
    ];
    if sampled {
        all.push(("logits", Bf16, vec![1, VOCAB as u64]));
    }
    all
}

/// The settled rows of a call.
pub(super) struct Values {
    pub hidden: Vec<u16>,
    pub embedding: Vec<u16>,
    pub fc_embedding: Vec<u16>,
    pub fc_hidden: Vec<u16>,
    pub attn_in: Vec<u16>,
    pub attn_out: Vec<u16>,
    pub mlp_in: Vec<u16>,
    pub routed: Vec<u16>,
    pub shared: Vec<u16>,
    pub gate: Vec<u16>,
    pub multi_out: Vec<u16>,
    pub single_out: Vec<u16>,
    /// Of the sampled row, or empty.
    pub logits: Vec<u16>,
    /// `GROUPS` group ids per row, -1 where there is none.
    pub groups: Vec<i32>,
    /// The position whose selection a row uses.
    pub selected_at: Vec<i64>,
}

/// Reads tensors of a call and holds them to [`tensors`].
pub(super) struct Reader<'a> {
    call: &'a Call,
    file: SavedTensors,
}

impl<'a> Reader<'a> {
    pub fn open(call: &'a Call) -> Result<Self> {
        let file = SavedTensors::open(&call.file).map_err(|e| bad(&call.name(), e))?;
        Ok(Self { call, file })
    }
    /// The bytes of the settled rows of a tensor.
    fn raw(&mut self, name: &str) -> Result<Vec<u8>> {
        let at = self.call.name();
        let wanted = tensors(self.call.rows, self.call.sampled);
        let (_, dtype, shape) = wanted
            .into_iter()
            .find(|t| t.0 == name)
            .ok_or_else(|| bad(&at, format!("no tensor {name} belongs here")))?;
        let (meta, mut raw) = self.file.read_raw(name).map_err(|e| bad(&at, e))?;
        if meta.dtype != dtype || meta.shape != shape {
            let why = format!("{name} is {:?} {:?}", meta.dtype, meta.shape);
            return Err(bad(&at, format!("{why}, expected {dtype:?} {shape:?}")));
        }
        if name != "logits" {
            raw.truncate(raw.len() / self.call.rows * self.call.settled);
        }
        Ok(raw)
    }
    pub fn bf16(&mut self, name: &str) -> Result<Vec<u16>> {
        let raw = self.raw(name)?;
        let words = raw.as_chunks().0.iter();
        Ok(words.map(|&c| u16::from_le_bytes(c)).collect())
    }
    fn i32(&mut self, name: &str) -> Result<Vec<i32>> {
        let raw = self.raw(name)?;
        let words = raw.as_chunks().0.iter();
        Ok(words.map(|&c| i32::from_le_bytes(c)).collect())
    }
    fn i64(&mut self, name: &str) -> Result<Vec<i64>> {
        let raw = self.raw(name)?;
        let words = raw.as_chunks().0.iter();
        Ok(words.map(|&c| i64::from_le_bytes(c)).collect())
    }
    pub fn values(mut self) -> Result<Values> {
        let call = self.call;
        let (ids, positions) = (self.i32("input_ids")?, self.i64("positions")?);
        let same = |(i, &id): (usize, &i32)| {
            i64::from(id) == i64::from(call.ids[i]) && positions[i] == (call.past + i) as i64
        };
        if !ids.iter().enumerate().all(same) {
            return Err(bad(
                &call.name(),
                "calls.jsonl names other ids or positions",
            ));
        }
        Ok(Values {
            hidden: self.bf16("hidden_states")?,
            embedding: self.bf16("embedding")?,
            fc_embedding: self.bf16("fc_embedding")?,
            fc_hidden: self.bf16("fc_hidden")?,
            attn_in: self.bf16("attn_in")?,
            attn_out: self.bf16("attn_out")?,
            mlp_in: self.bf16("mlp_in")?,
            routed: self.bf16("mlp_routed")?,
            shared: self.bf16("mlp_shared")?,
            gate: self.bf16("mlp_shared_gate")?,
            multi_out: self.bf16("multi_out")?,
            single_out: self.bf16("single_out")?,
            logits: if call.sampled {
                self.bf16("logits")?
            } else {
                Vec::new()
            },
            groups: self.i32("topk_indices")?,
            selected_at: self.i64("topk_positions")?,
        })
    }
}

/// The last row of `width` values.
pub(super) fn last<T>(x: &[T], width: usize) -> &[T] {
    &x[x.len() - width..]
}

/// Checks what ties `next` to `call`, the step before it in the same round: the hidden rows of the
/// sampled row, and the selection of `first`, step 1, with the position it was made at.
pub(super) fn chained(
    next: (&Call, &Values),
    call: &Values,
    first: (&Call, &Values),
) -> Result<()> {
    let at = next.0.name();
    if next.1.hidden != last(&call.multi_out, WIDTH) {
        return Err(bad(
            &at,
            "hidden_states are not the multi_out of the sampled row",
        ));
    }
    if next.1.groups != last(&first.1.groups, GROUPS)
        || next.1.selected_at != [(first.0.past + first.0.settled - 1) as i64]
    {
        return Err(bad(&at, "the selection is not that of step 1"));
    }
    Ok(())
}

/// The largest value, the gap to the largest of the others, and all ids that have it.
pub(super) fn best(logits: &[u16]) -> (f32, f32, Vec<u32>) {
    let value = |&v: &u16| bf16_to_f32(v);
    let top = logits.iter().map(value).fold(f32::NEG_INFINITY, f32::max);
    let ids: Vec<_> = (0..logits.len() as u32)
        .filter(|&i| value(&logits[i as usize]) == top)
        .collect();
    let others = logits.iter().map(value).filter(|&v| v < top);
    let second = others.fold(f32::NEG_INFINITY, f32::max);
    let gap = if ids.len() > 1 { 0. } else { top - second };
    (top, gap, ids)
}
