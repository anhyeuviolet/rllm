//! 16-head hashed N-gram row ID computation for Qwen4 PLE (`ngram_ids.py` parity).

use crate::qwen4::PleTable;
use crate::{Result, bail};

/// Default EOS token ID used by Qwen4-35B-A3B to reset N-gram history.
pub const DEFAULT_EOS_TOKEN_ID: i64 = 248_044;

/// Stateful per-batch N-gram token history across prefill and autoregressive decode.
#[derive(Debug, Clone)]
pub struct NgramHistory {
    context_len: usize,
    eos_token_id: i64,
    slots: Vec<Vec<i64>>,
}

impl NgramHistory {
    pub fn new(batch: usize, ngram_size: usize, eos_token_id: i64) -> Result<Self> {
        if batch == 0 || ngram_size < 2 {
            bail!("invalid NgramHistory geometry: batch={batch}, ngram_size={ngram_size}");
        }
        let context_len = ngram_size - 1;
        Ok(Self {
            context_len,
            eos_token_id,
            slots: vec![vec![eos_token_id; context_len]; batch],
        })
    }

    pub fn from_table(batch: usize, table: &PleTable, eos_token_id: i64) -> Result<Self> {
        Self::new(batch, table.multipliers.len(), eos_token_id)
    }

    pub fn eos_token_id(&self) -> i64 {
        self.eos_token_id
    }

    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.fill(self.eos_token_id);
        }
    }

    pub fn reset_slot(&mut self, batch_idx: usize) -> Result<()> {
        let Some(slot) = self.slots.get_mut(batch_idx) else {
            bail!(
                "batch index {batch_idx} out of range ({})",
                self.slots.len()
            );
        };
        slot.fill(self.eos_token_id);
        Ok(())
    }

    /// The tokens that the next call of `step` looks back on. Nothing else changes from step to
    /// step.
    pub fn context(&self, batch_idx: usize) -> Option<&[i64]> {
        self.slots.get(batch_idx).map(Vec::as_slice)
    }

    /// Continues where the history that gave `context` was.
    pub fn resume_slot(&mut self, batch_idx: usize, context: &[i64]) -> Result<()> {
        match self.slots.get_mut(batch_idx) {
            Some(slot) if slot.len() == context.len() => slot.copy_from_slice(context),
            _ => bail!("no slot {batch_idx} of {} tokens", context.len()),
        }
        Ok(())
    }

    /// Computes `[tokens.len(), table.head_rows.len()]` row IDs in row-major order for
    /// `batch_idx` and advances the saved token history.
    pub fn step(&mut self, batch_idx: usize, table: &PleTable, tokens: &[i64]) -> Result<Vec<u64>> {
        if batch_idx >= self.slots.len() {
            bail!(
                "batch index {batch_idx} out of range ({})",
                self.slots.len()
            );
        }
        let ngram_size = table.multipliers.len();
        if ngram_size != self.context_len + 1 {
            bail!(
                "table ngram_size {} does not match history {}",
                ngram_size,
                self.context_len + 1
            );
        }
        let heads = table.head_rows.len();
        if heads == 0 || !heads.is_multiple_of(ngram_size - 1) || table.head_offsets.len() != heads
        {
            bail!("invalid PleTable head layout: {heads} heads for ngram_size={ngram_size}");
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let heads_per_ngram = heads / (ngram_size - 1);

        let slot = &mut self.slots[batch_idx];
        let mut seq = Vec::with_capacity(self.context_len + tokens.len());
        seq.extend_from_slice(slot);
        seq.extend_from_slice(tokens);

        let mut out = Vec::with_capacity(tokens.len() * heads);
        let mut segment_start = 0usize;
        for pos in 0..seq.len() {
            if pos > 0 && seq[pos - 1] == self.eos_token_id {
                segment_start = pos;
            }
            if pos < self.context_len {
                continue;
            }
            let w0 = seq[pos];
            let mut mixed = w0.wrapping_mul(table.multipliers[0]);
            for order in 2..=ngram_size {
                let back = order - 1;
                let w = if pos - back >= segment_start {
                    seq[pos - back]
                } else {
                    self.eos_token_id
                };
                mixed ^= w.wrapping_mul(table.multipliers[back]);
                let first = (order - 2) * heads_per_ngram;
                for h in first..first + heads_per_ngram {
                    let size = i64::try_from(table.head_rows[h]).map_err(|_| {
                        crate::CheckpointError::Invalid(format!(
                            "head {h} row count {} overflows i64",
                            table.head_rows[h]
                        ))
                    })?;
                    let rem = mixed.rem_euclid(size) as u64;
                    out.push(rem + table.head_offsets[h]);
                }
            }
        }

        slot.copy_from_slice(&seq[seq.len() - self.context_len..]);
        Ok(out)
    }
}

/// Stateless helper computing `[tokens.len(), heads]` row IDs from an EOS-padded history.
pub fn compute_ngram_ids(table: &PleTable, tokens: &[i64], eos_token_id: i64) -> Result<Vec<u64>> {
    let mut history = NgramHistory::from_table(1, table, eos_token_id)?;
    history.step(0, table, tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_table() -> PleTable {
        // Large signed multipliers (including negative bits) and distinct prime head sizes.
        PleTable {
            multipliers: vec![
                3_000_000_000_001,
                -7_000_000_000_003_i64,
                11_000_000_000_005,
            ],
            head_rows: vec![101, 103, 107, 109],
            head_offsets: vec![0, 101, 204, 311],
            used_rows: 420,
            shards: 4,
            rows_per_shard: 105,
            row_bytes: 128,
        }
    }

    fn naive_py_step(tokens: &[i64], table: &PleTable, eos: i64) -> Vec<u64> {
        let mut rows = Vec::new();
        let mut segment = 0usize;
        for pos in 0..tokens.len() {
            if pos > 0 && tokens[pos - 1] == eos {
                segment = pos;
            }
            let w = |back: usize| {
                if pos >= back && pos - back >= segment {
                    tokens[pos - back]
                } else {
                    eos
                }
            };
            let mut mixed = w(0).wrapping_mul(table.multipliers[0]);
            for order in 2..=3 {
                mixed ^= w(order - 1).wrapping_mul(table.multipliers[order - 1]);
                let first = (order - 2) * 2;
                for h in first..first + 2 {
                    rows.push(
                        mixed.rem_euclid(table.head_rows[h] as i64) as u64 + table.head_offsets[h],
                    );
                }
            }
        }
        rows
    }

    #[test]
    fn matches_reference_formula_with_eos_resets_and_incremental_decode() {
        let table = test_table();
        let eos = DEFAULT_EOS_TOKEN_ID;
        let prompt = [42, 42, 42, eos, 99, 100, eos, eos, 7, i64::MAX / 4, 123_456];

        let full = compute_ngram_ids(&table, &prompt, eos).unwrap();
        assert_eq!(full, naive_py_step(&prompt, &table, eos));

        // Prefill prefix, then decode one token at a time (including EOS in middle).
        for split in 1..prompt.len() {
            let mut hist = NgramHistory::from_table(1, &table, eos).unwrap();
            let mut incremental = hist.step(0, &table, &prompt[..split]).unwrap();
            for &tok in &prompt[split..] {
                incremental.extend(hist.step(0, &table, &[tok]).unwrap());
            }
            assert_eq!(incremental, full, "mismatch at split={split}");
        }
    }

    #[test]
    fn another_history_resumes_from_the_context() {
        let table = test_table();
        let eos = DEFAULT_EOS_TOKEN_ID;
        let prompt = [42, eos, 99, 100, 7, eos, 8, 9];
        let full = compute_ngram_ids(&table, &prompt, eos).unwrap();
        for split in 0..prompt.len() {
            let mut first = NgramHistory::from_table(1, &table, eos).unwrap();
            let mut ids = first.step(0, &table, &prompt[..split]).unwrap();
            let mut second = NgramHistory::from_table(1, &table, eos).unwrap();
            second.step(0, &table, &[5, 6, 7]).unwrap();
            second.resume_slot(0, first.context(0).unwrap()).unwrap();
            assert_eq!(format!("{first:?}"), format!("{second:?}"));
            ids.extend(second.step(0, &table, &prompt[split..]).unwrap());
            assert_eq!(ids, full, "mismatch at split={split}");
            assert!(second.resume_slot(0, &[1]).is_err());
        }
    }

    #[test]
    fn handles_i64_min_wrap_without_overflow_panic() {
        let table = PleTable {
            multipliers: vec![i64::MIN, 1, 3],
            head_rows: vec![17, 19],
            head_offsets: vec![0, 17],
            used_rows: 36,
            shards: 1,
            rows_per_shard: 36,
            row_bytes: 128,
        };
        let ids = compute_ngram_ids(&table, &[1, 2], DEFAULT_EOS_TOKEN_ID).unwrap();
        assert_eq!(ids.len(), 4);
        assert!(ids.iter().all(|&id| id < 36));
    }
}
