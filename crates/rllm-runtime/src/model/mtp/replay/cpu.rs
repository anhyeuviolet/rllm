//! Arithmetic on the CPU, apart from every kernel of the card. The limit of the fusion comes from
//! here, and so do the made-up answers of the tests.
use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne};

const LANES: usize = 16;
/// Rows of `x` that share one pass over a weight matrix.
const BATCH: usize = 16;

pub(crate) fn widen(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&v| bf16_to_f32(v)).collect()
}

pub(crate) fn narrow(x: &[f32]) -> Vec<u16> {
    x.iter().map(|&v| f32_to_bf16_rne(v)).collect()
}

/// The nearest BF16 value.
pub(crate) fn round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(x))
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; LANES];
    let (a, rest_a) = a.as_chunks::<LANES>();
    let (b, rest_b) = b.as_chunks::<LANES>();
    for (a, b) in a.iter().zip(b) {
        for i in 0..LANES {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = rest_a.iter().zip(rest_b).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

/// Scales the noise of a made-up weight, so that a product over `k` values of size 1 has values of
/// size `out`. Raw noise drives every gate to 0 or 1, as no trained layer does.
#[cfg(test)]
pub(crate) fn tame(w: &mut crate::weights::Weight<u16>, k: usize, out: f32) -> crate::Result<()> {
    let stream = w.stream().clone();
    let by = out * (3. / k as f32).sqrt();
    let host = widen(&stream.clone_dtoh(&**w)?);
    let host: Vec<f32> = host.iter().map(|v| v * by).collect();
    *w = stream.clone_htod(&narrow(&host))?.into();
    Ok(())
}

/// Runs `work(first row, rows)` for pieces of `out`, whose rows are `width` wide, on every core.
pub(crate) fn by_rows(out: &mut [f32], width: usize, work: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = out.len() / width;
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let each = rows.div_ceil(cores).next_multiple_of(BATCH);
    if rows <= each {
        return work(0, out);
    }
    std::thread::scope(|scope| {
        for (i, piece) in out.chunks_mut(each * width).enumerate() {
            let work = &work;
            scope.spawn(move || work(i * each, piece));
        }
    });
}

/// `x` times the transpose of `w`, in f32. Both have rows of `k` values.
pub(crate) fn matmul(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    let n = w.len() / k;
    let mut out = vec![0f32; x.len() / k * n];
    by_rows(&mut out, n, |first, piece| {
        for (batch, out) in piece.chunks_mut(BATCH * n).enumerate() {
            let x = &x[(first + batch * BATCH) * k..];
            for (j, w) in w.chunks_exact(k).enumerate() {
                for (out, x) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
                    out[j] = dot(x, w);
                }
            }
        }
    });
    out
}

/// RMSNorm over groups of `group` values, with a weight `1 + w` for every value of a row.
pub(crate) fn rms_norm(x: &[f32], w: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    by_rows(&mut out, w.len(), |first, piece| {
        for (at, out) in piece.chunks_exact_mut(group).enumerate() {
            let x = &x[first * w.len() + at * group..][..group];
            let w = &w[at * group % w.len()..][..group];
            let scale = 1. / (dot(x, x) / group as f32 + eps).sqrt();
            for ((out, x), w) in out.iter_mut().zip(x).zip(w) {
                *out = x * scale * (1. + w);
            }
        }
    });
    out
}

/// The input of the MTP layer: two norms, two projections, and their sum on every branch.
pub(crate) struct Fuse {
    /// Of the embedding, then of the hidden rows.
    pub norms: [Vec<f32>; 2],
    pub fc: [Vec<f32>; 2],
    pub hidden: usize,
    pub eps: f32,
}

impl Fuse {
    fn project(&self, side: usize, x: &[u16], each: impl Fn(Vec<f32>) -> Vec<f32>) -> Vec<f32> {
        let w = &self.norms[side];
        let norm = each(rms_norm(&widen(x), w, w.len(), self.eps));
        each(matmul(&norm, &self.fc[side], self.hidden))
    }
    /// The two projections, with BF16 rounding after the norm and after the product.
    pub fn parts(&self, embedding: &[u16], hidden: &[u16]) -> [Vec<u16>; 2] {
        let round = |x: Vec<f32>| widen(&narrow(&x));
        [
            narrow(&self.project(0, embedding, round)),
            narrow(&self.project(1, hidden, round)),
        ]
    }
    /// BF16 rounding after every operation.
    pub fn stepwise(&self, embedding: &[u16], hidden: &[u16]) -> Vec<u16> {
        let [e, h] = self.parts(embedding, hidden);
        fused(&widen(&e), &widen(&h), self.hidden)
    }
    /// f32 throughout, rounded once at the end.
    pub fn once(&self, embedding: &[u16], hidden: &[u16]) -> Vec<u16> {
        let keep = |x: Vec<f32>| x;
        let e = self.project(0, embedding, keep);
        let h = self.project(1, hidden, keep);
        fused(&e, &h, self.hidden)
    }
}

/// The embedding added to every branch: f32, then rounded to BF16, as `hc_combine_norm` of vLLM
/// stores the sum before it goes on.
pub(crate) fn fused(embedding: &[f32], hidden: &[f32], width: usize) -> Vec<u16> {
    let branches = hidden.len() / embedding.len();
    hidden
        .chunks_exact(width)
        .enumerate()
        .flat_map(|(i, branch)| {
            let e = &embedding[i / branches * width..][..width];
            branch.iter().zip(e).map(|(h, e)| f32_to_bf16_rne(h + e))
        })
        .collect()
}

/// Norm, down, SiLU, up, gates and the mean of the four branches.
pub(crate) struct Mixer {
    pub norm: Vec<f32>,
    pub down: Vec<f32>,
    pub up: Vec<f32>,
    /// Empty in the final mixer, which injects nothing.
    pub inject: Vec<f32>,
    pub hidden: usize,
    pub eps: f32,
}

impl Mixer {
    /// The mixed rows, and the logits of the injection. With `fused` the gates stay in f32 and only
    /// the mean is rounded, as in vLLM's `hc_gate_mix` and `hc_up_gate_mix`. Without, every
    /// operation is rounded to BF16, as in the reference and in rllm.
    pub fn mix(&self, x: &[u16], fused: bool) -> (Vec<u16>, Vec<f32>) {
        let (hidden, width) = (self.hidden, self.norm.len());
        let bf16 = |x: Vec<f32>| widen(&narrow(&x));
        let step = |x: f32| if fused { x } else { round(x) };
        let y = bf16(rms_norm(&widen(x), &self.norm, hidden, self.eps));
        let mut v = bf16(matmul(&y, &self.down, width));
        for v in &mut v {
            let quarter = step(*v / 4.);
            *v = round(quarter * sigmoid(quarter));
        }
        let gates = matmul(&v, &self.up, self.up.len() / width);
        let mut mixed = vec![0f32; x.len() / 4];
        for (i, (y, &gate)) in y.iter().zip(&gates).enumerate() {
            mixed[i / width * hidden + i % hidden] += step(step(sigmoid(step(gate))) * y);
        }
        mixed.iter_mut().for_each(|v| *v /= 4.);
        let injection = match self.inject.len() {
            0 => Vec::new(),
            _ => bf16(matmul(&y, &self.inject, width)),
        };
        (narrow(&mixed), injection)
    }
}

/// `routed + sigmoid(gate) * shared`, rounded once at the end.
pub(crate) fn merged(routed: &[u16], shared: &[u16], gate: &[u16], width: usize) -> Vec<u16> {
    routed
        .iter()
        .zip(shared)
        .enumerate()
        .map(|(i, (&r, &s))| {
            let open = sigmoid(bf16_to_f32(gate[i / width]));
            f32_to_bf16_rne(bf16_to_f32(r) + open * bf16_to_f32(s))
        })
        .collect()
}
