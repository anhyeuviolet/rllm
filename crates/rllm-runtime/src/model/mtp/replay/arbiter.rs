//! The answers of Transformers on the recorded inputs, as `tools/target/ref/mtp_arbiter.py` writes
//! them. They judge the experts, the final mixer and the selection in place of vLLM, which
//! computes the experts with other weights and rounds the other two elsewhere.
#[cfg(test)]
use super::recording::last;
use super::recording::{Call, Case, GROUPS, H, Values, WIDTH};
use crate::{Result, RuntimeError};
use rllm_checkpoint::safetensors::{SavedDtype, SavedTensors};
use serde::Deserialize;
use std::{fs, path::Path};

/// The answers to one call, for its settled rows.
pub(super) struct Answer {
    pub routed: Vec<u16>,
    pub shared: Vec<u16>,
    pub gate: Vec<u16>,
    /// The sum of the routed and the shared expert.
    pub merged: Vec<u16>,
    /// The same sum with the linear layers computed the other valid way.
    pub merged_other: Vec<u16>,
    /// Of the sampled row, or empty.
    pub single_out: Vec<u16>,
    pub single_out_other: Vec<u16>,
    /// Of a call of step 1 with rows beyond the budget.
    pub selection: Option<Selection>,
}

/// The selection of the rows that see more groups than the budget, from row `first` on.
pub(super) struct Selection {
    pub first: usize,
    groups: Vec<i32>,
    in_pieces: Vec<i32>,
    width: usize,
    scores: Vec<f32>,
    exact: Vec<f32>,
}

/// One row of a [`Selection`].
pub(super) struct Picked<'a> {
    pub groups: &'a [i32],
    /// The same indexer when the rows arrive in other pieces.
    pub in_pieces: &'a [i32],
    /// Its scores, and those without any rounding to BF16.
    pub scores: &'a [f32],
    pub exact: &'a [f32],
}

impl Selection {
    /// The row `row` of the call at position `at`, if it is beyond the budget.
    pub fn row(&self, row: usize, at: usize) -> Option<Picked<'_>> {
        let i = row.checked_sub(self.first)?;
        let groups = (at + 1) / 4;
        Some(Picked {
            groups: &self.groups[i * GROUPS..][..GROUPS],
            in_pieces: &self.in_pieces[i * GROUPS..][..GROUPS],
            scores: &self.scores[i * self.width..][..groups],
            exact: &self.exact[i * self.width..][..groups],
        })
    }
}

fn bad(at: &str, why: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::Verification(format!("arbiter: {at}: {why}"))
}

/// Holds the run of the arbiter to the recording: `arbiter.json` is what it writes last.
pub(super) fn check(dir: &Path, cases: &[Case]) -> Result<()> {
    #[derive(Deserialize)]
    struct Run {
        device: String,
        variant: String,
        torch: String,
        cases: Vec<String>,
        calls: usize,
        rows: usize,
        over_budget: usize,
    }
    let bytes = fs::read(dir.join("arbiter.json")).map_err(|e| bad("arbiter.json", e))?;
    let run: Run = serde_json::from_slice(&bytes)?;
    if let Some(case) = cases.iter().find(|c| !run.cases.contains(&c.name)) {
        return Err(bad(&case.name, "no answers for this case"));
    }
    println!(
        "ARBITER device={:?} variant={} torch={} cases={} calls={} rows={} over_budget={}",
        run.device,
        run.variant,
        run.torch,
        run.cases.len(),
        run.calls,
        run.rows,
        run.over_budget
    );
    Ok(())
}

/// A number per row that tells one recorded input from another, as `stamp` in `mtp_arbiter.py`.
fn stamps(x: &[u16], width: usize) -> impl Iterator<Item = i64> {
    x.chunks_exact(width).map(|row| {
        let words = row.iter().zip(1i64..);
        words.map(|(&word, i)| i64::from(word) * i).sum()
    })
}

/// The answers to `call`, whose recorded values are `v`.
pub(super) fn read(dir: &Path, call: &Call, v: &Values) -> Result<Answer> {
    let at = call.name();
    let path = dir
        .join(&call.case)
        .join(format!("call-{:05}.safetensors", call.n));
    let mut file = SavedTensors::open(&path).map_err(|e| bad(&at, e))?;
    // The bytes of a tensor of a known shape.
    let mut raw = |name: &str, dtype: SavedDtype, shape: &[usize]| -> Result<Vec<u8>> {
        let (meta, raw) = file.read_raw(name).map_err(|e| bad(&at, e))?;
        if meta.dtype != dtype
            || !meta
                .shape
                .iter()
                .map(|&n| n as usize)
                .eq(shape.iter().copied())
        {
            let why = format!("{name} is {:?} {:?}", meta.dtype, meta.shape);
            return Err(bad(&at, format!("{why}, expected {dtype:?} {shape:?}")));
        }
        Ok(raw)
    };
    let n = call.settled;
    let recorded = [
        stamps(&v.attn_in, H).collect::<Vec<_>>(),
        stamps(&v.mlp_in, H).collect(),
        stamps(&v.multi_out, WIDTH).collect(),
    ];
    let seen = raw("stamps", SavedDtype::I64, &[n, 3])?;
    for (i, &seen) in seen.as_chunks().0.iter().enumerate() {
        if i64::from_le_bytes(seen) != recorded[i % 3][i / 3] {
            let what = ["attn_in", "mlp_in", "multi_out"][i % 3];
            let why = format!("the arbiter read another {what} in row {}", i / 3);
            return Err(bad(&at, why));
        }
    }
    let mut bf16 = |name: &str, shape: &[usize]| -> Result<Vec<u16>> {
        let raw = raw(name, SavedDtype::Bf16, shape)?;
        let words = raw.as_chunks().0.iter();
        Ok(words.map(|&c| u16::from_le_bytes(c)).collect())
    };
    let (routed, shared) = (bf16("routed", &[n, H])?, bf16("shared", &[n, H])?);
    let (gate, merged) = (bf16("gate", &[n, 1])?, bf16("mlp_out", &[n, H])?);
    let merged_other = bf16("mlp_out_other", &[n, H])?;
    let (mut single_out, mut single_out_other) = (Vec::new(), Vec::new());
    if call.sampled {
        single_out = bf16("single_out", &[1, H])?;
        single_out_other = bf16("single_out_other", &[1, H])?;
    }
    let end = call.past + n;
    let selection = if call.step == 1 && end / 4 > GROUPS {
        // Position `p` sees `(p + 1) / 4` whole groups.
        let first = (GROUPS * 4 + 3).saturating_sub(call.past);
        let (rows, width) = (n - first, end / 4);
        let mut i32s = |name: &str| -> Result<Vec<i32>> {
            let raw = raw(name, SavedDtype::I32, &[rows, GROUPS])?;
            let words = raw.as_chunks().0.iter();
            Ok(words.map(|&c| i32::from_le_bytes(c)).collect())
        };
        let (groups, in_pieces) = (i32s("groups")?, i32s("groups_in_pieces")?);
        let mut f32s = |name: &str| -> Result<Vec<f32>> {
            let raw = raw(name, SavedDtype::F32, &[rows, width])?;
            let words = raw.as_chunks().0.iter();
            Ok(words.map(|&c| f32::from_le_bytes(c)).collect())
        };
        Some(Selection {
            first,
            groups,
            in_pieces,
            width,
            scores: f32s("scores")?,
            exact: f32s("exact_scores")?,
        })
    } else {
        None
    };
    Ok(Answer {
        routed,
        shared,
        gate,
        merged,
        merged_other,
        single_out,
        single_out_other,
        selection,
    })
}

/// Name, shape and bytes of a tensor.
#[cfg(test)]
type Item = (&'static str, Vec<u64>, Vec<u8>);

/// What the arbiter would write for a call if it agreed with the recording, for the made-up one of
/// the tests. `scores` gives those of the rows from the one it gets on.
#[cfg(test)]
pub(super) fn written(
    call: &Call,
    v: &Values,
    merged: &[u16],
    scores: impl FnOnce(usize) -> Vec<f32>,
) -> Vec<Item> {
    let n = call.settled;
    let words = |x: &[u16]| x.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let columns = [
        stamps(&v.attn_in, H).collect::<Vec<_>>(),
        stamps(&v.mlp_in, H).collect(),
        stamps(&v.multi_out, WIDTH).collect(),
    ];
    let seen = (0..n).flat_map(|row| columns.each_ref().map(|c| c[row]));
    let (rows, wide) = (n as u64, H as u64);
    let mut items = vec![
        (
            "stamps",
            vec![rows, 3],
            seen.flat_map(i64::to_le_bytes).collect(),
        ),
        ("routed", vec![rows, wide], words(&v.routed)),
        ("shared", vec![rows, wide], words(&v.shared)),
        ("gate", vec![rows, 1], words(&v.gate)),
        ("mlp_out", vec![rows, wide], words(merged)),
        ("mlp_out_other", vec![rows, wide], words(merged)),
    ];
    if call.sampled {
        let row = words(last(&v.single_out, H));
        items.push(("single_out", vec![1, wide], row.clone()));
        items.push(("single_out_other", vec![1, wide], row));
    }
    let end = call.past + n;
    if call.step == 1 && end / 4 > GROUPS {
        let first = (GROUPS * 4 + 3).saturating_sub(call.past);
        let rows = (n - first) as u64;
        let groups = v.groups[first * GROUPS..].iter();
        let groups: Vec<u8> = groups.flat_map(|g| g.to_le_bytes()).collect();
        for name in ["groups", "groups_in_pieces"] {
            items.push((name, vec![rows, GROUPS as u64], groups.clone()));
        }
        let scores = scores(first).into_iter();
        let scores: Vec<u8> = scores.flat_map(f32::to_le_bytes).collect();
        for name in ["scores", "exact_scores"] {
            items.push((name, vec![rows, (end / 4) as u64], scores.clone()));
        }
    }
    items
}
