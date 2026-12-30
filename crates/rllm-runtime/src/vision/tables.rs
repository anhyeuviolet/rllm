//! What the grid alone decides, computed on the host in float32 with the operations of
//! Transformers 5.27.1 in their order (`vision_utils.py`, `HF:1707-1824`): the taps and weights
//! of the position table, the rotary angles, and the pixel values. Also the GELUs in float64
//! that the kernels are held to.
//!
//! Follows code of Transformers, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.

use rllm_checkpoint::fp8::f32_to_bf16_rne;

/// Values of one patch: 3 colours x 2 frames x 16 x 16, as the image processor stores them.
pub const PATCH_VALUES: usize = 1536;
/// Side of the learned position grid (`num_position_embeddings` 2,304).
pub const SIDE: usize = 48;
/// Patches merged into one token along each side.
pub const MERGE: usize = 2;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 72;
/// Frequencies for each of the two axes: a quarter of the head.
pub const FREQS: usize = HEAD_DIM / 4;
/// Angles of one patch: the frequencies of its row, then those of its column. The rotation
/// uses them twice, as `torch.cat([freq, freq])` does.
pub const ANGLES: usize = 2 * FREQS;
pub const ROPE_THETA: f64 = 10_000.0;

/// Which of the computations a port gets wrong easily is put in on purpose, to see that a check
/// catches it. `None` everywhere but in that test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistake {
    /// erf in the blocks, where the model has tanh.
    ErfInBlocks,
    /// tanh in the merger, where the model has erf.
    TanhInMerger,
    /// cos and sin rounded to BF16, as the text model has them.
    CosSinBf16,
    /// 1e-5 in every layer norm.
    Eps1e5,
    /// Rows and columns swapped in the rotation.
    RowsColumnsSwapped,
    /// No rotation at all.
    NoRotation,
    /// Half-pixel centres in the position table instead of corners on corners.
    HalfPixel,
    /// Every attention slice one query short, so that its last row keeps what was there.
    SliceBorder,
}

impl Mistake {
    pub const ALL: [(&'static str, Mistake); 8] = [
        ("erf-in-blocks", Self::ErfInBlocks),
        ("tanh-in-merger", Self::TanhInMerger),
        ("cos-sin-bf16", Self::CosSinBf16),
        ("eps-1e-5", Self::Eps1e5),
        ("rows-columns-swapped", Self::RowsColumnsSwapped),
        ("no-rotation", Self::NoRotation),
        ("half-pixel", Self::HalfPixel),
        ("slice-border", Self::SliceBorder),
    ];

    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == name).map(|&(_, m)| m)
    }
}

/// The 256 pixel values: `(x - 127.5) / 127.5` in float32 (`vision.py`, `pixel_values`), then
/// rounded to BF16 as the encoder's input.
pub fn pixel_values() -> ([f32; 256], [u16; 256]) {
    // `torch.tensor(0.5) * (1.0 / (1 / 255))` is a float32 product: 0.5 x 255.0.
    let middle = 0.5f32 * (1.0f64 / (1.0f64 / 255.0)) as f32;
    let mut values = [0f32; 256];
    let mut bf16 = [0u16; 256];
    for (x, (v, b)) in values.iter_mut().zip(&mut bf16).enumerate() {
        *v = (x as f32 - middle) / middle;
        *b = f32_to_bf16_rne(*v);
    }
    (values, bf16)
}

/// Row and column of patch `i` in a grid `gh` x `gw`, in the order of the patches: the four of
/// a merged token together (`get_vision_position_ids`).
pub fn position(i: usize, gw: usize) -> (usize, usize) {
    let blocks_w = gw / MERGE;
    let in_col = i % MERGE;
    let in_row = (i / MERGE) % MERGE;
    let block_col = (i / (MERGE * MERGE)) % blocks_w;
    let block_row = i / (MERGE * MERGE * blocks_w);
    (block_row * MERGE + in_row, block_col * MERGE + in_col)
}

/// Taps into the 48 rows (or columns) of the learned grid and their weights, for `index` of
/// `size` (`_interpolation_axis_taps_weights`, bilinear, border padding). Every step is the
/// float32 operation that torch does, in its order.
fn axis_taps(index: usize, size: usize, corners: bool) -> ([usize; 2], [f32; 2]) {
    let i = index as f32;
    let src = if corners {
        i * (SIDE - 1) as f32 / size.saturating_sub(1).max(1) as f32
    } else {
        (i + 0.5) * SIDE as f32 / size as f32 - 0.5
    };
    let floor = src.floor();
    let mut taps = [0; 2];
    let mut weights = [0f32; 2];
    for offset in 0..2 {
        let raw = floor as i64 + offset as i64;
        taps[offset] = raw.clamp(0, SIDE as i64 - 1) as usize;
        let distance = (src - floor - offset as f32).abs();
        weights[offset] = (1.0 - distance).max(0.0);
    }
    (taps, weights)
}

/// Rows of the position table and their weights for every patch, four each
/// (`get_vision_interpolation_indices_and_weights`, corners on corners).
pub fn interpolation(
    gh: usize,
    gw: usize,
    corners: bool,
    index: &mut Vec<i32>,
    weight: &mut Vec<f32>,
) {
    index.clear();
    weight.clear();
    for i in 0..gh * gw {
        let (row, col) = position(i, gw);
        let (ht, hw) = axis_taps(row, gh, corners);
        let (wt, ww) = axis_taps(col, gw, corners);
        for a in 0..2 {
            for b in 0..2 {
                index.push((ht[a] * SIDE + wt[b]) as i32);
                weight.push(hw[a] * ww[b]);
            }
        }
    }
}

/// `1 / theta ^ (2j / 36)` in float32, as the rotary module makes it on the CPU. The power is
/// rounded once from float64; that gives torch's 18 values bit for bit.
pub fn inverse_frequencies() -> [f32; FREQS] {
    let mut out = [0f32; FREQS];
    for (j, f) in out.iter_mut().enumerate() {
        let exponent = (2 * j) as f32 / (2 * FREQS) as f32;
        let power = ROPE_THETA.powf(exponent as f64) as f32;
        *f = 1.0 / power;
    }
    out
}

/// cos and sin of every patch, 36 each: the angles of its row, then of its column. The angle is
/// the float32 product of the position and the frequency; cos and sin of it are rounded once
/// from float64, so that every machine gives the same bits.
pub fn rotary(
    gh: usize,
    gw: usize,
    mistake: Option<Mistake>,
    cos: &mut Vec<f32>,
    sin: &mut Vec<f32>,
) {
    let freqs = inverse_frequencies();
    let side = gh.max(gw);
    let mut table_cos = vec![0f32; side * FREQS];
    let mut table_sin = vec![0f32; side * FREQS];
    for p in 0..side {
        for (j, f) in freqs.iter().enumerate() {
            let angle = (p as f32 * f) as f64;
            let (mut c, mut s) = (angle.cos() as f32, angle.sin() as f32);
            if mistake == Some(Mistake::CosSinBf16) {
                c = rllm_checkpoint::fp8::bf16_to_f32(f32_to_bf16_rne(c));
                s = rllm_checkpoint::fp8::bf16_to_f32(f32_to_bf16_rne(s));
            }
            table_cos[p * FREQS + j] = c;
            table_sin[p * FREQS + j] = s;
        }
    }
    cos.clear();
    sin.clear();
    for i in 0..gh * gw {
        let (mut row, mut col) = position(i, gw);
        if mistake == Some(Mistake::RowsColumnsSwapped) {
            (row, col) = (col, row);
        }
        for p in [row, col] {
            cos.extend_from_slice(&table_cos[p * FREQS..(p + 1) * FREQS]);
            sin.extend_from_slice(&table_sin[p * FREQS..(p + 1) * FREQS]);
        }
    }
}

/// GELU with tanh, exactly: `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`. `1 + tanh z`
/// is written as `2 / (1 + e^(-2z))` so that nothing cancels for negative x.
pub fn gelu_tanh_exact(x: f64) -> f64 {
    let beta = (2.0 / std::f64::consts::PI).sqrt();
    let z = beta * (x + 0.044715 * x * x * x);
    0.5 * x * (2.0 / (1.0 + (-2.0 * z).exp()))
}

/// GELU with erf, exactly: `x Phi(x) = 0.5 x erfc(-x / sqrt 2)`.
pub fn gelu_erf_exact(x: f64) -> f64 {
    0.5 * x * erfc(-x / std::f64::consts::SQRT_2)
}

/// erfc in float64, to about 1e-14 relative. The positive series of erf below 2.5, the
/// continued fraction of erfc above. std has no erf.
pub fn erfc(z: f64) -> f64 {
    if z < 0.0 {
        return 2.0 - erfc(-z);
    }
    if z < 2.5 {
        return 1.0 - erf_series(z);
    }
    // erfc z = e^(-z^2) / sqrt(pi) / (z + (1/2) / (z + 1 / (z + (3/2) / (z + ...)))), by Lentz.
    let tiny = 1e-300;
    let mut f = z;
    let mut c = z;
    let mut d = 0.0;
    for n in 1..500 {
        let a = n as f64 / 2.0;
        d = z + a * d;
        d = if d.abs() < tiny { tiny } else { d };
        c = z + a / c;
        c = if c.abs() < tiny { tiny } else { c };
        d = 1.0 / d;
        let step = c * d;
        f *= step;
        if (step - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (-z * z).exp() / std::f64::consts::PI.sqrt() / f
}

/// erf z = 2 / sqrt(pi) e^(-z^2) sum 2^n z^(2n+1) / (1 3 5 ... (2n+1)): every term is positive.
fn erf_series(z: f64) -> f64 {
    let mut term = z;
    let mut sum = z;
    let mut n = 0.0;
    while term > sum * 1e-17 {
        n += 1.0;
        term *= 2.0 * z * z / (2.0 * n + 1.0);
        sum += term;
    }
    2.0 / std::f64::consts::PI.sqrt() * (-z * z).exp() * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_go_four_by_four() {
        // A grid of 4 x 6: the first token is patches (0,0) (0,1) (1,0) (1,1).
        let got: Vec<_> = (0..8).map(|i| position(i, 6)).collect();
        assert_eq!(
            got,
            [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3)
            ]
        );
        assert_eq!(position(12, 6), (2, 0));
    }

    #[test]
    fn corners_fall_on_corners() {
        let (mut index, mut weight) = (Vec::new(), Vec::new());
        interpolation(16, 16, true, &mut index, &mut weight);
        assert_eq!(index.len(), 256 * 4);
        // The first patch is the first entry, the last patch the last entry, with weight one.
        assert_eq!((index[0], weight[0]), (0, 1.0));
        let last = index.len() - 4;
        let at = index[last..]
            .iter()
            .zip(&weight[last..])
            .find(|(_, w)| **w == 1.0);
        assert_eq!(at.map(|(i, _)| *i), Some(2303));
        for w in weight.chunks(4) {
            let total: f32 = w.iter().sum();
            assert!((total - 1.0).abs() < 1e-6, "{w:?}");
        }
        // Half-pixel centres put the first patch inside the grid, not on its corner.
        interpolation(16, 16, false, &mut index, &mut weight);
        assert_eq!(index[0], 49);
    }

    #[test]
    #[allow(clippy::excessive_precision)] // as torch printed them
    fn frequencies_are_those_of_torch() {
        // Printed by the rotary module of Transformers 5.27.1 on the CPU.
        let torch = [
            1.0f32,
            0.5994842052459717,
            0.35938137769699097,
            0.2154434472322464,
            0.1291549652814865,
            0.07742635905742645,
            0.04641588404774666,
            0.027825593948364258,
            0.01668100617825985,
            0.009999999776482582,
            0.005994841456413269,
            0.0035938138607889414,
            0.002154434332624078,
            0.001291549764573574,
            0.0007742635789327323,
            0.00046415894757956266,
            0.00027825593133457005,
            0.00016681010311003774,
        ];
        assert_eq!(inverse_frequencies(), torch);
    }

    #[test]
    fn rotary_rows_then_columns() {
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        rotary(4, 6, None, &mut cos, &mut sin);
        assert_eq!(cos.len(), 24 * ANGLES);
        // Patch 5 is row 0, column 3: its row angles are all zero.
        assert!(
            cos[5 * ANGLES..5 * ANGLES + FREQS]
                .iter()
                .all(|&c| c == 1.0)
        );
        assert_eq!(sin[5 * ANGLES + FREQS], (3.0f64).sin() as f32);
        let (mut swapped, mut unused) = (Vec::new(), Vec::new());
        rotary(
            4,
            6,
            Some(Mistake::RowsColumnsSwapped),
            &mut swapped,
            &mut unused,
        );
        assert_ne!(cos, swapped);
    }

    #[test]
    fn erf_and_gelu() {
        // erf 1, erfc 3 and erfc 6 from tables.
        assert!((1.0 - erfc(1.0) - 0.842_700_792_949_714_9).abs() < 1e-15);
        assert!((erfc(3.0) / 2.209_049_699_858_544e-5 - 1.0).abs() < 1e-13);
        assert!((erfc(6.0) / 2.151_973_671_249_892e-17 - 1.0).abs() < 1e-12);
        // Both sides of 2.5, where the series hands over to the continued fraction.
        assert!((erfc(2.5 - 1e-12) / 4.069_520_174_449_59e-4 - 1.0).abs() < 1e-10);
        assert!((erfc(2.5 + 1e-12) / 4.069_520_174_449_59e-4 - 1.0).abs() < 1e-10);
        assert_eq!(gelu_erf_exact(0.0), 0.0);
        assert!((gelu_erf_exact(1.0) - 0.841_344_746_068_542_9).abs() < 1e-15);
        assert!((gelu_tanh_exact(1.0) - 0.841_191_990_608_276_8).abs() < 1e-15);
        assert!(gelu_tanh_exact(-5.0) < 0.0 && gelu_erf_exact(-30.0) < 0.0);
    }

    #[test]
    fn pixel_values_are_symmetric() {
        let (values, bf16) = pixel_values();
        assert_eq!((values[0], values[255]), (-1.0, 1.0));
        assert_eq!(values[128], 0.5 / 127.5);
        assert_eq!(bf16[0], 0xBF80);
    }
}
