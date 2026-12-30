//! What the replay of the MTP layer needs from inside the experts: which of them, and with which
//! scores, give a recorded output that is beyond its limit.
use super::*;

/// Experts to look for in a recorded output at most.
const SOUGHT: usize = 16;

/// Experts of a row from the best on: the higher logit first, of equal ones the lower expert.
fn ranking(logits: &[u16]) -> Vec<usize> {
    let value = |i: usize| bf16_to_f32(logits[i]);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| value(b).total_cmp(&value(a)).then(a.cmp(&b)));
    order
}

/// What separates the eighth expert from the ninth.
pub(crate) fn router_gap(logits: &[u16]) -> f64 {
    let order = ranking(logits);
    let value = |i: usize| f64::from(bf16_to_f32(logits[order[i]]));
    value(7) - value(8)
}

/// A recorded routed output as a sum of rllm's own experts.
pub(crate) struct Fit {
    /// Expert, its score in the recorded output, and its score in rllm, 0 if it was not taken.
    pub scores: Vec<(usize, f64, f64)>,
    /// What the sum leaves over.
    pub rest: crate::replay::DiffMetrics,
    /// What the recorded scores instead of rllm's add to the output of the row.
    pub change: Vec<f64>,
}

/// The weights with which the rows of `x` add up to `y` most closely.
fn least_squares(x: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let n = x.len();
    let row = |i: usize| {
        (0..n)
            .map(move |j| dot(&x[i], &x[j]))
            .chain([dot(&x[i], y)])
    };
    let mut m: Vec<Vec<f64>> = (0..n).map(|i| row(i).collect()).collect();
    for k in 0..n {
        let pivot = (k..n).max_by(|&a, &b| m[a][k].abs().total_cmp(&m[b][k].abs()));
        m.swap(k, pivot.unwrap_or(k));
        let from = m[k].clone();
        // Rows that say nothing new get no weight.
        if from[k].abs() < 1e-12 {
            continue;
        }
        for (i, to) in m.iter_mut().enumerate() {
            let by = if i == k { 0. } else { to[k] / from[k] };
            to.iter_mut()
                .zip(&from)
                .for_each(|(to, from)| *to -= by * from);
        }
    }
    let weight = |k: usize| {
        if m[k][k].abs() < 1e-12 {
            0.
        } else {
            m[k][n] / m[k][k]
        }
    };
    (0..n).map(weight).collect()
}

impl DecoderOps {
    /// Looks in `want`, the recorded routed output of the row `x`, for the eight experts of
    /// `logits` and for those at most `cut` below the eighth.
    pub(crate) fn fit_experts(
        &self,
        x: &[u16],
        logits: &[u16],
        want: &[u16],
        cut: f64,
        layer: &DecoderLayer,
    ) -> Result<Fit> {
        let order = ranking(logits);
        let value = |i: usize| f64::from(bf16_to_f32(logits[i]));
        let last = value(order[7]);
        let sought: Vec<usize> = order
            .iter()
            .copied()
            .enumerate()
            .filter(|&(place, i)| place < 8 || last - value(i) <= cut)
            .map(|(_, i)| i)
            .take(SOUGHT)
            .collect();
        let ids: Vec<i32> = sought.iter().map(|&i| i as i32).collect();
        // Every expert alone, with a score of 1.
        let one = vec![rllm_checkpoint::fp8::f32_to_bf16_rne(1.); ids.len()];
        let out = layer.experts.routed(
            &self.fp8,
            &self.stream.clone_htod(&x.repeat(ids.len()))?,
            &ids,
            &self.stream.clone_htod(&one)?,
            1,
        )?;
        let wide = |x: &[u16]| {
            x.iter()
                .map(|&v| bf16_to_f32(v).into())
                .collect::<Vec<f64>>()
        };
        let out = self.stream.clone_dtoh(&*out)?;
        let outputs: Vec<_> = out.chunks_exact(self.h).map(wide).collect();
        let scores = least_squares(&outputs, &wide(want));
        let mut sum = vec![0f64; want.len()];
        for (output, score) in outputs.iter().zip(&scores) {
            sum.iter_mut()
                .zip(output)
                .for_each(|(s, v)| *s += score * v);
        }
        let sum: Vec<u16> = sum
            .iter()
            .map(|&v| rllm_checkpoint::fp8::f32_to_bf16_rne(v as f32))
            .collect();
        let all: f64 = order[..8]
            .iter()
            .map(|&i| (value(i) - value(order[0])).exp())
            .sum();
        let ours = |place: usize, i: usize| {
            let taken = place < 8;
            f64::from(u8::from(taken)) * (value(i) - value(order[0])).exp() / all
        };
        let pairs = sought.iter().zip(scores).enumerate();
        let scores: Vec<_> = pairs
            .map(|(place, (&i, score))| (i, score, ours(place, i)))
            .collect();
        let mut change = vec![0f64; want.len()];
        for (output, (_, theirs, ours)) in outputs.iter().zip(&scores) {
            let by = theirs - ours;
            change
                .iter_mut()
                .zip(output)
                .for_each(|(c, v)| *c += by * v);
        }
        Ok(Fit {
            scores,
            rest: diff_bf16(&sum, want)?,
            change,
        })
    }

    /// The routed output of the row `x` with the ninth expert in place of the eighth.
    #[cfg(test)]
    pub(crate) fn with_the_ninth(&mut self, x: &[u16], layer: &DecoderLayer) -> Result<Vec<u16>> {
        let x = self.stream.clone_htod(x)?;
        let routing = self.route_rows(&x, layer)?;
        let logits = self.stream.clone_dtoh(&*routing.logits)?;
        let mut ids = ranking(&logits);
        ids.truncate(9);
        ids.remove(7);
        let powers: Vec<f32> = ids.iter().map(|&i| bf16_to_f32(logits[i]).exp()).collect();
        let sum: f32 = powers.iter().sum();
        let score = |p: &f32| rllm_checkpoint::fp8::f32_to_bf16_rne(p / sum);
        let scores: Vec<u16> = powers.iter().map(score).collect();
        let ids: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        let scores = self.stream.clone_htod(&scores)?;
        let out = layer.experts.routed(&self.fp8, &x, &ids, &scores, 8)?;
        Ok(self.stream.clone_dtoh(&*out)?)
    }

    /// Routed output, shared output and its gate by the separate kernels of the reference replay,
    /// for the made-up recording of the tests. With `rows` the router is that of a decode step.
    #[cfg(test)]
    pub(crate) fn separate(
        &mut self,
        x: &Buffer,
        layer: &DecoderLayer,
        rows: bool,
    ) -> Result<[Vec<u16>; 3]> {
        let routing = if rows {
            self.route_rows(x, layer)?
        } else {
            self.router(x, layer)?
        };
        let ids = self.stream.clone_dtoh(&*routing.ids)?;
        let routed = layer
            .experts
            .routed(&self.fp8, x, &ids, &routing.scores, 8)?;
        let (shared, gate) = layer.experts.shared(&mut self.bf, &self.fp8, x)?;
        Ok([
            self.stream.clone_dtoh(&*routed)?,
            self.stream.clone_dtoh(&*shared)?,
            self.stream.clone_dtoh(&*gate)?,
        ])
    }
}

/// What the experts of a tamed layer read. It has to outlive them.
#[cfg(test)]
pub(crate) struct NoiseExperts {
    bytes: CudaSlice<u8>,
    scales: CudaSlice<f32>,
}

#[cfg(test)]
impl NoiseExperts {
    pub(crate) fn new(stream: &Arc<CudaStream>, t: &TextConfig) -> Result<Self> {
        let len = (t.moe_intermediate_size * t.hidden_size) as usize;
        let noise = crate::step::testing::noise(stream, len + 256 * 64, 777)?;
        let fp8 = |&v: &u16| rllm_checkpoint::fp8::f32_to_fp8_e4m3_rne(bf16_to_f32(v));
        let bytes: Vec<u8> = stream.clone_dtoh(&noise)?.iter().map(fp8).collect();
        // Products over 2,048 values of size 1 have values of size 1.
        let scale = (3. / t.hidden_size as f32).sqrt();
        Ok(Self {
            bytes: stream.clone_htod(&bytes)?,
            scales: stream.clone_htod(&vec![scale; len / (128 * 128)])?,
        })
    }
}

/// Name, FP8 weights and scales of a projection.
#[cfg(test)]
type HostExpert = (String, Vec<u8>, Vec<u8>);

#[cfg(test)]
impl DecoderLayer {
    /// Noise of the size of trained weights.
    pub(crate) fn tamed(mut self, stream: &Arc<CudaStream>, noise: &NoiseExperts) -> Result<Self> {
        use crate::model::mtp::replay::cpu::tame;
        use cudarc::driver::DevicePtr;
        for hyper in [&mut self.attn, &mut self.mlp] {
            tame(&mut hyper.norm, 3, 0.2)?;
            tame(&mut hyper.down, 8192, 4.)?;
            tame(&mut hyper.up, 256, 3.)?;
            tame(&mut hyper.inject, 8192, 2.)?;
        }
        tame(&mut self.router, 2048, 4.)?;
        let e = &mut self.experts;
        for (shift, of) in [&mut e.gate, &mut e.up, &mut e.down]
            .into_iter()
            .enumerate()
        {
            // Each expert reads the same noise from a place of its own.
            let first = noise.bytes.device_ptr(stream).0;
            let place = |i: u64| first + (i * 5 + shift as u64) % 256 * 64;
            of.weights = stream.clone_htod(&(0..256).map(place).collect::<Vec<_>>())?;
            of.scales = stream.clone_htod(&[noise.scales.device_ptr(stream).0; 256])?;
        }
        tame(&mut e.shared_gate, 2048, 1.)?;
        tame(&mut e.shared_up, 2048, 1.)?;
        tame(&mut e.shared_down, e.shared, 1.)?;
        tame(&mut e.shared_logit, 2048, 1.)?;
        Ok(self)
    }
    /// The BF16 weights by their names in a checkpoint.
    pub(crate) fn named(&self) -> Vec<(String, &Weight<u16>)> {
        let mut all = Vec::new();
        for (block, w) in [("attn", &self.attn), ("mlp", &self.mlp)] {
            for (name, w) in [
                ("hc_norm", &w.norm),
                ("input_mix_weight_down", &w.down),
                ("input_mix_weight_up", &w.up),
                ("block_inject_weight", &w.inject),
            ] {
                all.push((format!("{block}_hyper_connection.{name}"), w));
            }
        }
        let e = &self.experts;
        for (name, w) in [
            ("gate", &self.router),
            ("shared_expert.gate_proj", &e.shared_gate),
            ("shared_expert.up_proj", &e.shared_up),
            ("shared_expert.down_proj", &e.shared_down),
            ("shared_expert_gate", &e.shared_logit),
        ] {
            all.push((format!("mlp.{name}"), w));
        }
        all
    }
    /// The FP8 weights and the scales of every expert, by their names in a checkpoint.
    pub(crate) fn named_experts(&self, stream: &Arc<CudaStream>) -> Result<Vec<HostExpert>> {
        let e = &self.experts;
        let mut all = Vec::new();
        for (name, of) in [
            ("gate_proj", &e.gate),
            ("up_proj", &e.up),
            ("down_proj", &e.down),
        ] {
            let places = (
                stream.clone_dtoh(&of.weights)?,
                stream.clone_dtoh(&of.scales)?,
            );
            let read = |at: u64, len: usize| -> Result<Vec<u8>> {
                // SAFETY: the made-up experts own `len` bytes there, and the view does not free them.
                let view = unsafe { stream.upgrade_device_ptr::<u8>(at, len) };
                let host = stream.clone_dtoh(&view);
                view.leak();
                Ok(host?)
            };
            for (i, (&weights, &scales)) in places.0.iter().zip(&places.1).enumerate() {
                let len = e.hidden * e.inter;
                all.push((
                    format!("mlp.experts.{i}.{name}"),
                    read(weights, len)?,
                    read(scales, len / (128 * 128) * 4)?,
                ));
            }
        }
        Ok(all)
    }
}

#[cfg(test)]
impl HyperWeights {
    /// Norm, down, up and injection, for the made-up recording of the tests.
    pub(crate) fn host(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 4]> {
        let read = |w: &Weight<u16>| -> Result<Vec<f32>> {
            let host = stream.clone_dtoh(&**w)?;
            Ok(host.iter().map(|&v| bf16_to_f32(v)).collect())
        };
        Ok([
            read(&self.norm)?,
            read(&self.down)?,
            read(&self.up)?,
            read(&self.inject)?,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;

    #[test]
    fn the_gap_is_between_the_eighth_and_the_ninth() {
        let mut logits = [bf(0.); 256];
        for (i, v) in logits.iter_mut().take(8).enumerate() {
            *v = bf(8. - i as f32);
        }
        // The eighth has 1.
        assert_eq!(router_gap(&logits), 1.);
        logits[200] = bf(0.875);
        assert_eq!(router_gap(&logits), 0.125);
        // An equal logit of a higher id stays out.
        logits[100] = bf(1.);
        assert_eq!(router_gap(&logits), 0.);
        assert_eq!(ranking(&logits)[6..10], [6, 7, 100, 200]);
    }

    #[test]
    fn a_sum_gives_its_weights_back() {
        let x = [
            vec![1., 0., 2., 1.],
            vec![0., 3., 1., 1.],
            vec![2., 1., 0., 1.],
        ];
        let y: Vec<f64> = (0..4).map(|i| 0.5 * x[0][i] + 0.25 * x[2][i]).collect();
        let w = least_squares(&x, &y);
        for (w, want) in w.iter().zip([0.5, 0., 0.25]) {
            assert!((w - want).abs() < 1e-9, "{w} {want}");
        }
        // The same row twice, as two experts with one output.
        let w = least_squares(&[x[0].clone(), x[0].clone()], &x[0]);
        assert!((w[0] + w[1] - 1.).abs() < 1e-9, "{w:?}");
    }
}
