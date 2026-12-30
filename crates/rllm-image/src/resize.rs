//! `smart_resize` of the Qwen2-VL image processor and the resize that the service runs on it:
//! torch's antialiased bicubic (a = -0.5) on uint8, across first then down, each pass rounded to
//! 8 bits, with weights in whole numbers of 16 bits (`UpSampleKernel.cpp`,
//! `_compute_index_ranges_int16_weights`). The weights are computed in f64 in the same order of
//! operations as torch, so the whole numbers are the same.
//!
//! Follows code of PyTorch, BSD-3-Clause, and Transformers, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.

use crate::error::ImageError;

/// Each side of the resized image is a multiple of this (patch 16 x merge 2).
pub const FACTOR: u64 = 32;
/// Fewest and most pixels after the resize (`preprocessor_config.json`).
pub const MIN_PIXELS: u64 = 65_536;
pub const MAX_PIXELS: u64 = 16_777_216;
/// The long side may be at most this many times the short side.
pub const MAX_RATIO: u64 = 200;

/// Python's `round(n / 32) * 32`: halves go to the even multiple.
fn round_half_even(n: u64) -> u64 {
    let (q, r) = (n / FACTOR, n % FACTOR);
    let q = match r.cmp(&(FACTOR / 2)) {
        std::cmp::Ordering::Less => q,
        std::cmp::Ordering::Greater => q + 1,
        std::cmp::Ordering::Equal => q + (q & 1),
    };
    q.saturating_mul(FACTOR)
}

/// The size after the resize, (height, width), exactly as `smart_resize` in Python.
pub fn smart_resize(height: u64, width: u64) -> Result<(u64, u64), ImageError> {
    if height == 0 || width == 0 {
        return Err(ImageError::ZeroSize);
    }
    // max / min > 200 in floats is max > 200 * min for any size that fits in memory.
    if height.max(width) as u128 > MAX_RATIO as u128 * height.min(width) as u128 {
        return Err(ImageError::AspectRatio { width, height });
    }
    // Products in u128: no overflow for any u64 input. The exact product, made a float, then
    // divided by a power of two, is what Python's int / int gives.
    let product = height as u128 * width as u128;
    let (mut h, mut w) = (round_half_even(height), round_half_even(width));
    let rounded = h as u128 * w as u128;
    if rounded > MAX_PIXELS as u128 {
        let beta = (product as f64 / MAX_PIXELS as f64).sqrt();
        h = FACTOR.max(((height as f64 / beta / FACTOR as f64).floor() as u64) * FACTOR);
        w = FACTOR.max(((width as f64 / beta / FACTOR as f64).floor() as u64) * FACTOR);
    } else if rounded < MIN_PIXELS as u128 {
        let beta = (MIN_PIXELS as f64 / product as f64).sqrt();
        h = (height as f64 * beta / FACTOR as f64).ceil() as u64 * FACTOR;
        w = (width as f64 * beta / FACTOR as f64).ceil() as u64 * FACTOR;
    }
    Ok((h, w))
}

/// torch's `aa_filter` for bicubic, a = -0.5.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// The weights of one axis: for each output pixel its first input pixel and its taps, and the
/// number of fraction bits of the taps.
pub(crate) struct Axis {
    pub bits: u32,
    pub taps: usize,
    pub first: Vec<usize>,
    pub count: Vec<usize>,
    /// `taps` weights per output pixel; unused ones are zero.
    pub weights: Vec<i32>,
}

pub(crate) fn axis(before: usize, after: usize) -> Axis {
    let scale = before as f64 / after as f64;
    // support = interp_size / 2 (* scale when shrinking), interp_size = 4 for bicubic.
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let taps = support.ceil() as usize * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut first = Vec::with_capacity(after);
    let mut count = Vec::with_capacity(after);
    let mut real = vec![0f64; after * taps];
    let mut most = 0f64;
    for i in 0..after {
        let center = scale * (i as f64 + 0.5);
        // static_cast<int64_t> truncates towards zero.
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xsize = ((center + support + 0.5) as i64).min(before as i64) - xmin;
        let xsize = xsize.clamp(0, taps as i64) as usize;
        let w = &mut real[i * taps..(i + 1) * taps];
        let mut total = 0f64;
        for (j, wj) in w.iter_mut().enumerate().take(xsize) {
            *wj = cubic(((j as i64 + xmin) as f64 - center + 0.5) * invscale);
            total += *wj;
        }
        if total != 0.0 {
            for wj in w.iter_mut().take(xsize) {
                *wj /= total;
                most = most.max(*wj);
            }
        }
        first.push(xmin as usize);
        count.push(xsize);
    }
    let mut bits = 0u32;
    while bits < 22 {
        let next = (0.5 + most * (1u64 << (bits + 1)) as f64) as i64;
        if next >= 1 << 15 {
            break;
        }
        bits += 1;
    }
    let weights = real
        .iter()
        .map(|&w| {
            let v = w * (1u64 << bits) as f64;
            (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i16 as i32
        })
        .collect();
    Axis {
        bits,
        taps,
        first,
        count,
        weights,
    }
}

/// One pass along the width of an RGB image.
fn across(src: &[u8], height: usize, width: usize, out_w: usize) -> Vec<u8> {
    let a = axis(width, out_w);
    let mut out = vec![0u8; height * out_w * 3];
    let round = 1i32 << (a.bits - 1);
    for y in 0..height {
        let row = &src[y * width * 3..(y + 1) * width * 3];
        let dst = &mut out[y * out_w * 3..(y + 1) * out_w * 3];
        for x in 0..out_w {
            let w = &a.weights[x * a.taps..x * a.taps + a.count[x]];
            let base = a.first[x] * 3;
            let (mut r, mut g, mut b) = (round, round, round);
            for (k, &wk) in w.iter().enumerate() {
                let p = base + k * 3;
                r += wk * row[p] as i32;
                g += wk * row[p + 1] as i32;
                b += wk * row[p + 2] as i32;
            }
            dst[x * 3] = (r >> a.bits).clamp(0, 255) as u8;
            dst[x * 3 + 1] = (g >> a.bits).clamp(0, 255) as u8;
            dst[x * 3 + 2] = (b >> a.bits).clamp(0, 255) as u8;
        }
    }
    out
}

/// One pass along the height of an RGB image.
fn down(src: &[u8], height: usize, width: usize, out_h: usize) -> Vec<u8> {
    let a = axis(height, out_h);
    let stride = width * 3;
    let mut out = vec![0u8; out_h * stride];
    let round = 1i32 << (a.bits - 1);
    let mut acc = vec![0i32; stride];
    for y in 0..out_h {
        let w = &a.weights[y * a.taps..y * a.taps + a.count[y]];
        acc.fill(round);
        for (k, &wk) in w.iter().enumerate() {
            let row = &src[(a.first[y] + k) * stride..(a.first[y] + k + 1) * stride];
            for (s, &p) in acc.iter_mut().zip(row) {
                *s += wk * p as i32;
            }
        }
        for (d, &s) in out[y * stride..(y + 1) * stride].iter_mut().zip(&acc) {
            *d = (s >> a.bits).clamp(0, 255) as u8;
        }
    }
    out
}

/// Resizes RGB pixels to `out_h` x `out_w`. An axis that keeps its size is not touched.
pub fn resize_rgb(src: &[u8], height: usize, width: usize, out_h: usize, out_w: usize) -> Vec<u8> {
    assert_eq!(
        src.len(),
        height * width * 3,
        "RGB pixels of the given size"
    );
    let across_done;
    let mid: &[u8] = if out_w != width {
        across_done = across(src, height, width, out_w);
        &across_done
    } else {
        src
    };
    if out_h != height {
        down(mid, height, out_w, out_h)
    } else {
        mid.to_vec()
    }
}
