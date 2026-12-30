//! What the replay of the MTP layer needs from inside the attention: a recorded selection against
//! that of the card, and the scores of the groups by the CPU, which judge a swapped group.
use super::*;
use crate::model::mtp::replay::cpu;
use rllm_checkpoint::fp8::bf16_to_f32;

/// The rotary embedding on the first 64 values, with the roundings of `rotate` in `attention.cu`.
fn rotate(x: &mut [f32], at: usize, theta: f32) {
    let (cos, sin) = rotary(at, 1, theta);
    let from = x[..64].to_vec();
    for (j, x) in x[..64].iter_mut().enumerate() {
        let other = if j < 32 { -from[j + 32] } else { from[j - 32] };
        let turned = cpu::round(other * bf16_to_f32(sin[j]));
        *x = cpu::round(cpu::round(from[j] * bf16_to_f32(cos[j])) + turned);
    }
}

fn rounded(mut x: Vec<f32>) -> Vec<f32> {
    x.iter_mut().for_each(|v| *v = cpu::round(*v));
    x
}

/// The indexer on the CPU, over the recorded inputs of one case.
pub(crate) struct HostIndex {
    /// The projections to the four query heads and to the key.
    query: Vec<f32>,
    key: Vec<f32>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    eps: f32,
    theta: f32,
    /// 128 values for every whole group so far.
    compressed: Vec<f32>,
}

impl HostIndex {
    pub fn new(ops: &AttentionOps, w: &QsaWeights) -> Result<Self> {
        let read = |w: &Weight<u16>| -> Result<Vec<f32>> {
            let host = ops.stream.clone_dtoh(&**w)?;
            Ok(cpu::widen(&host))
        };
        let mut query = read(&w.index)?;
        let key = query.split_off(512 * H);
        Ok(Self {
            query,
            key,
            query_norm: read(&w.iqn)?,
            key_norm: read(&w.ikn)?,
            eps: ops.eps,
            theta: ops.theta,
            compressed: Vec::new(),
        })
    }
    /// Forgets the groups that reach beyond the first `positions` positions.
    pub fn rewind(&mut self, positions: usize) {
        self.compressed.truncate(positions / 4 * 128);
    }
    /// The scores of the whole groups that position `at` sees. `x` has the inputs of all
    /// positions up to it.
    pub fn scores(&mut self, x: &[u16], at: usize) -> Vec<f32> {
        let groups = (at + 1) / 4;
        let done = self.compressed.len() / 128;
        if done < groups {
            let rows = cpu::widen(&x[done * 4 * H..groups * 4 * H]);
            let keys = rounded(cpu::matmul(&rows, &self.key, H));
            for (i, keys) in keys.as_chunks::<512>().0.iter().enumerate() {
                let mean =
                    |j| cpu::round((0..4usize).map(|t| keys[t * 128 + j]).sum::<f32>() * 0.25);
                let mean: Vec<f32> = (0..128).map(mean).collect();
                let mut key = rounded(cpu::rms_norm(&mean, &self.key_norm, 128, self.eps));
                rotate(&mut key, (done + i) * 4, self.theta);
                self.compressed.extend(key);
            }
        }
        let query = rounded(cpu::matmul(&cpu::widen(&x[at * H..][..H]), &self.query, H));
        let mut query = query
            .as_chunks::<128>()
            .0
            .iter()
            .fold(Vec::new(), |mut all, head| {
                all.extend(rounded(cpu::rms_norm(
                    head,
                    &self.query_norm,
                    128,
                    self.eps,
                )));
                all
            });
        let heads = query.as_chunks_mut::<128>().0.iter_mut();
        heads.for_each(|head| rotate(head, at, self.theta));
        let score = |key: &[f32]| {
            let heads = query.as_chunks::<128>().0.iter();
            heads.map(|head| cpu::dot(head, key).max(0.)).sum()
        };
        self.compressed[..groups * 128]
            .as_chunks::<128>()
            .0
            .iter()
            .map(|key| score(key))
            .collect()
    }
}

/// Recorded group ids of the row at position `at`, as the picks of the card: the tokens of the
/// groups, then those of the open group.
fn as_picks(groups: &[i32], at: usize, budget: usize) -> Vec<i32> {
    let kept = groups.iter().filter(|&&g| g >= 0);
    let mut picks: Vec<i32> = kept.flat_map(|&g| (0..4).map(move |j| g * 4 + j)).collect();
    picks.extend(((at + 1) / 4 * 4..=at).map(|p| p as i32));
    picks.resize(picks.len().max(budget + 3), -1);
    picks
}

/// Holds the picks of the row at position `at` to the recorded groups by the rule of
/// `replay_attention`: the same set, or, where the budget drops groups, how far the farthest
/// swapped group is from the cut, as a share of the best score. An error is no valid selection.
pub(crate) fn compare_groups(
    got: &[i32],
    groups: &[i32],
    at: usize,
    budget: usize,
    scores: impl FnOnce() -> Vec<f32>,
) -> Result<Option<f64>> {
    let want = as_picks(groups, at, budget);
    let sorted = |x: &[i32]| {
        let mut x = x.to_vec();
        x.sort_unstable();
        x
    };
    let scores = if sorted(got) == sorted(&want) {
        vec![0.; ((at + 1) / 4).max(1)]
    } else {
        let scores = scores();
        if scores.is_empty() { vec![0.] } else { scores }
    };
    let (different, farthest) = swapped_groups(got, &want, &scores, at, budget)?;
    Ok((different > 0).then_some(farthest))
}

/// How far apart two lists of group ids of the row at position `at` are, as [`compare_groups`] has
/// it, the cut being that of `want`.
pub(crate) fn groups_apart(
    got: &[i32],
    want: &[i32],
    at: usize,
    budget: usize,
    scores: &[f32],
) -> Result<Option<f64>> {
    let got = as_picks(got, at, budget);
    compare_groups(&got, want, at, budget, || scores.to_vec())
}

#[cfg(test)]
impl QsaWeights {
    /// Noise of the size of trained weights.
    pub(crate) fn tamed(mut self) -> Result<Self> {
        for w in [&mut self.q, &mut self.k, &mut self.v, &mut self.index] {
            cpu::tame(w, H, 1.)?;
        }
        cpu::tame(&mut self.o, 4096, 2.)?;
        // The first two query heads look for opposite things, so that one of them always finds
        // something. A group that all heads turn down scores 0, which is a tie with others.
        let stream = self.index.stream().clone();
        let mut index = stream.clone_dtoh(&*self.index)?;
        for i in 0..128 * H {
            index[128 * H + i] = index[i] ^ 0x8000;
        }
        self.index = stream.clone_htod(&index)?.into();
        // Around 0 in the weight `1 + w` of a norm.
        for w in [&mut self.qn, &mut self.kn, &mut self.iqn, &mut self.ikn] {
            cpu::tame(w, 3, 0.2)?;
        }
        Ok(self)
    }
    /// The weights by their names in a checkpoint.
    pub(crate) fn named(&self) -> [(&'static str, &Weight<u16>); 9] {
        [
            ("q_proj", &self.q),
            ("k_proj", &self.k),
            ("v_proj", &self.v),
            ("o_proj", &self.o),
            ("q_norm", &self.qn),
            ("k_norm", &self.kn),
            ("indexer.index_qk_proj", &self.index),
            ("indexer.q_layernorm", &self.iqn),
            ("indexer.k_layernorm", &self.ikn),
        ]
    }
}

/// The whole block on the CPU, for the made-up recording of the tests.
#[cfg(test)]
pub(crate) struct HostAttention {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    eps: f32,
    theta: f32,
    budget: usize,
    /// 512 values per position.
    keys: Vec<f32>,
    values: Vec<f32>,
}

#[cfg(test)]
impl HostAttention {
    pub fn new(ops: &AttentionOps, w: &QsaWeights) -> Result<Self> {
        let read =
            |w: &Weight<u16>| -> Result<Vec<f32>> { Ok(cpu::widen(&ops.stream.clone_dtoh(&**w)?)) };
        Ok(Self {
            q: read(&w.q)?,
            k: read(&w.k)?,
            v: read(&w.v)?,
            o: read(&w.o)?,
            qn: read(&w.qn)?,
            kn: read(&w.kn)?,
            eps: ops.eps,
            theta: ops.theta,
            budget: ops.budget,
            keys: Vec::new(),
            values: Vec::new(),
        })
    }
    /// Drops what positions from `past` on left behind, and writes the rows there.
    pub fn write(&mut self, x: &[u16], past: usize) {
        self.keys.truncate(past * 512);
        self.values.truncate(past * 512);
        assert_eq!(self.keys.len(), past * 512);
        let x = cpu::widen(x);
        let keys = rounded(cpu::matmul(&x, &self.k, H));
        for (i, head) in keys.as_chunks::<256>().0.iter().enumerate() {
            let mut key = rounded(cpu::rms_norm(head, &self.kn, 256, self.eps));
            rotate(&mut key, past + i / 2, self.theta);
            self.keys.extend(key);
        }
        self.values.extend(rounded(cpu::matmul(&x, &self.v, H)));
    }
    /// The output of rows whose queries are at `past` and on. Row `i` reads the groups `i` of
    /// `groups` and the open group of position `seen[i]`.
    pub fn read(&self, x: &[u16], past: usize, groups: &[i32], seen: &[usize]) -> Vec<u16> {
        let qg = rounded(cpu::matmul(&cpu::widen(x), &self.q, H));
        let mut core = vec![0f32; seen.len() * 4096];
        cpu::by_rows(&mut core, 4096, |first, piece| {
            for (i, out) in piece.as_chunks_mut::<4096>().0.iter_mut().enumerate() {
                let row = first + i;
                let picks = as_picks(&groups[row * 512..][..512], seen[row], self.budget);
                let picks: Vec<_> = picks.iter().filter(|&&p| p >= 0).collect();
                for (h, out) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                    let qg = &qg[row * 8192 + h * 512..][..512];
                    let mut query = rounded(cpu::rms_norm(&qg[..256], &self.qn, 256, self.eps));
                    rotate(&mut query, past + row, self.theta);
                    let place = |p: i32| (p as usize * 2 + h / 8) * 256;
                    let score = |&&p: &&i32| cpu::dot(&query, &self.keys[place(p)..][..256]) / 16.;
                    let scores: Vec<f32> = picks.iter().map(score).collect();
                    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                    let sum: f32 = weights.iter().sum();
                    for (&&p, w) in picks.iter().zip(&weights) {
                        let values = &self.values[place(p)..][..256];
                        out.iter_mut().zip(values).for_each(|(o, v)| *o += w * v);
                    }
                    for (o, gate) in out.iter_mut().zip(&qg[256..]) {
                        *o = cpu::round(*o / sum * cpu::sigmoid(*gate));
                    }
                }
            }
        });
        cpu::narrow(&cpu::matmul(&core, &self.o, 4096))
    }
}

/// The groups that the indexer keeps: the best scores, of equal ones the lower group.
#[cfg(test)]
pub(crate) fn select(scores: &[f32]) -> Vec<i32> {
    let mut order: Vec<i32> = (0..scores.len() as i32).collect();
    order.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    order.resize(512, -1);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_groups_are_held_by_the_rule_of_the_indexer() -> Result<()> {
        // Position 9 sees two whole groups and two tokens of the third.
        let mut groups = vec![1, 0];
        groups.resize(512, -1);
        let mut got = vec![0, 1, 2, 3, 4, 5, 6, 7];
        got.resize(2048, -1);
        got.extend([8, 9, -1]);
        let none = || panic!("equal sets need no scores");
        assert_eq!(compare_groups(&got, &groups, 9, 2048, none)?, None);
        // A group missing, one twice, and one that is not whole yet.
        for wrong in [[1, -1], [1, 1], [1, 2]] {
            groups[..2].copy_from_slice(&wrong);
            assert!(compare_groups(&got, &groups, 9, 2048, || vec![1., 1.]).is_err());
        }
        // With a budget of one group, the other one is 0.1 of the best score away.
        let got = [0, 1, 2, 3, 8, 9, -1];
        let far = compare_groups(&got, &[1], 9, 4, || vec![0.9, 1.])?.unwrap();
        assert!((far - 0.1).abs() < 1e-6);
        Ok(())
    }
}
