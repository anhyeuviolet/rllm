//! The encoder held to the answers of `tools/target/ref/vision.py make`: every saved block from
//! its saved input with the fixed limits of `vision_tolerance.json`, the whole encoder without a
//! limit, and direct checks of what the block limits do not catch.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use cudarc::driver::CudaContext;
use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne};
use rllm_checkpoint::safetensors::{SavedDtype, SavedTensors};

use super::encoder::{Encoded, Encoder, Image, Limits, NORM_EPS, Site};
use super::tables::{self, ANGLES, HEAD_DIM, HEADS, Mistake, PATCH_VALUES};
use crate::replay::{DiffMetrics, ToleranceFile, diff_bf16};
use crate::summary::Summary;
use crate::{Result, RuntimeError};

const HIDDEN: usize = HEADS * HEAD_DIM;
/// Parts that have a limit, all of which must be in the tolerance file.
pub const PARTS: [&str; 7] = [
    "patch_embed",
    "pos_embed",
    "norm",
    "attn",
    "mlp",
    "block",
    "merger",
];
/// Images above this many patches keep only these blocks (`vision.py`, SAVE_ALL_MOST).
const SAVE_ALL_MOST: usize = 500;
const SOME_BLOCKS: [usize; 3] = [0, 13, 26];

pub struct Options<'a> {
    pub image: Option<&'a str>,
    pub mistake: Option<Mistake>,
    pub rows: Option<usize>,
    pub queries: Option<usize>,
    pub gpu: usize,
}

/// The worst case of one part over all cases.
#[derive(Default)]
struct Worst {
    cases: usize,
    rel: f64,
    rel_at: String,
    peak: f64,
    peak_at: String,
}

impl Worst {
    fn add(&mut self, d: &DiffMetrics, at: &str) {
        self.cases += 1;
        if d.rel_l2 >= self.rel {
            self.rel = d.rel_l2;
            self.rel_at = at.into();
        }
        if d.peak >= self.peak {
            self.peak = d.peak;
            self.peak_at = at.into();
        }
    }
}

fn read_u8(saved: &mut SavedTensors, key: &str) -> Result<(Vec<u64>, Vec<u8>)> {
    let (meta, raw) = saved.read_raw(key)?;
    if meta.dtype != SavedDtype::U8 {
        return Err(RuntimeError::Invalid(format!(
            "{key}: expected U8, got {:?}",
            meta.dtype
        )));
    }
    Ok((meta.shape, raw))
}

/// Steps of float32 between two values, 0 when equal (also +0 and -0).
pub fn ulps(a: f32, b: f32) -> u64 {
    if a == b {
        return 0;
    }
    let key = |x: f32| {
        let bits = x.to_bits() as i64;
        if bits < 0x8000_0000 {
            bits
        } else {
            0x8000_0000 - bits
        }
    };
    key(a).abs_diff(key(b))
}

/// Holds the kernel's GELU over every BF16 value against the exact one in float64. A value is
/// right when it is the exact one rounded, or when the error that float32 arithmetic of the
/// formula may make (`1 + erf` and `1 + tanh` lose about 2e-7 against one, times x / 2) reaches
/// a rounding boundary and the value is one of the two sides. Returns (exact, on a boundary,
/// wrong, first wrong input).
pub fn judge_gelu(got: &[u16], exact: fn(f64) -> f64) -> (usize, usize, usize, Option<u16>) {
    let (mut same, mut boundary, mut wrong, mut first) = (0, 0, 0, None);
    for (bits, &y) in got.iter().enumerate() {
        let x = bf16_to_f32(bits as u16);
        if !x.is_finite() {
            continue;
        }
        let r = exact(x as f64);
        let y = bf16_to_f32(y) as f64;
        let e = 1.2e-7 * x.abs() as f64 + 2.4e-7 * r.abs();
        let near = |v: f64| bf16_to_f32(f32_to_bf16_rne(v as f32)) as f64;
        if y == near(r) {
            same += 1;
        } else if y == near(r - e) || y == near(r + e) || (y - r).abs() <= e {
            boundary += 1;
        } else {
            wrong += 1;
            first.get_or_insert(bits as u16);
        }
    }
    (same, boundary, wrong, first)
}

/// One finding of the direct checks.
fn finding(failed: &mut usize, ok: bool, line: String) {
    println!("CHECK {} {line}", if ok { "ok" } else { "FAILED" });
    if !ok {
        *failed += 1;
    }
}

/// The direct checks that need no image: the pixel values, both GELUs, eps.
fn direct_checks(encoder: &mut Encoder, ref_dir: &Path, failed: &mut usize) -> Result<()> {
    let mut values = SavedTensors::open(&ref_dir.join("values.safetensors"))?;
    let (_, want32) = values.read_f32("float32")?;
    let (_, want16) = values.read_bf16("bf16")?;
    let (got32, got16) = tables::pixel_values();
    finding(
        failed,
        want32.as_slice() == got32 && want16.as_slice() == got16,
        "pixel values: 256 of float32 and BF16 equal to values.safetensors".into(),
    );

    let all: Vec<u16> = (0..=u16::MAX).collect();
    for (site, name, exact) in [
        (
            Site::Block,
            "tanh in the blocks",
            tables::gelu_tanh_exact as fn(f64) -> f64,
        ),
        (Site::Merger, "erf in the merger", tables::gelu_erf_exact),
    ] {
        let got = encoder.gelu_values(site, &all)?;
        let (same, boundary, wrong, first) = judge_gelu(&got, exact);
        finding(
            failed,
            wrong == 0,
            format!(
                "gelu {name}: {same} equal to the exact value rounded, {boundary} on a rounding boundary, {wrong} wrong{}",
                first.map_or(String::new(), |b| format!(
                    ", first at x = {}",
                    bf16_to_f32(b)
                ))
            ),
        );
    }

    // Rows of +-2^-10, +-2^-11 and +-2^-9: their variance is about eps, so eps 1e-5 for 1e-6
    // moves every value. Held against float64 with the weights of the first block's norm1.
    let gamma = encoder
        .weights()
        .read(encoder.stream(), "blocks.0.norm1.weight")?;
    let beta = encoder
        .weights()
        .read(encoder.stream(), "blocks.0.norm1.bias")?;
    let mut rows = Vec::new();
    for scale in [-10, -11, -9, -12] {
        let v = 2f32.powi(scale);
        rows.extend(
            (0..HIDDEN).map(|c| f32_to_bf16_rne(if (c * 7) % 3 == 0 { v } else { -v * 0.5 })),
        );
    }
    let got = encoder.norm_rows(0, &rows)?;
    let mut want = Vec::with_capacity(rows.len());
    for row in rows.chunks(HIDDEN) {
        let x: Vec<f64> = row.iter().map(|&b| bf16_to_f32(b) as f64).collect();
        let mean = x.iter().sum::<f64>() / HIDDEN as f64;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / HIDDEN as f64;
        let rstd = 1.0 / (var + NORM_EPS as f64).sqrt();
        for (c, v) in x.iter().enumerate() {
            let y = bf16_to_f32(gamma[c]) as f64 * (v - mean) * rstd + bf16_to_f32(beta[c]) as f64;
            want.push(f32_to_bf16_rne(y as f32));
        }
    }
    let d = diff_bf16(&got, &want)?;
    finding(
        failed,
        d.rel_l2 <= 2f64.powi(-9),
        format!(
            "layer norm eps {NORM_EPS:e}: rows of variance near eps, rel_l2 {:.6} peak {:.6} against float64 (limit 2^-9)",
            d.rel_l2, d.peak
        ),
    );
    Ok(())
}

/// The tables of an image on the card against those of the reference, and the rotation against
/// the same arithmetic on the host.
fn table_checks(
    encoder: &mut Encoder,
    embed: &mut SavedTensors,
    name: &str,
    grid: [usize; 3],
    failed: &mut usize,
) -> Result<()> {
    let n = grid[1] * grid[2];
    let (index, weight, cos, sin) = encoder.tables_on_card()?;
    let (_, want_index) = embed.read_i64("interp_indices")?;
    let (_, want_weight) = embed.read_f32("interp_weights")?;
    let (_, want_ids) = embed.read_i64("position_ids")?;
    let (_, want_cos) = embed.read_f32("cos")?;
    let (_, want_sin) = embed.read_f32("sin")?;
    let same_index = index.iter().zip(&want_index).all(|(&a, &b)| a as i64 == b)
        && want_index.len() == index.len();
    let ids: Vec<i64> = (0..n)
        .flat_map(|i| {
            let (r, c) = tables::position(i, grid[2]);
            [r as i64, c as i64]
        })
        .collect();
    let weight_ulps = weight
        .iter()
        .zip(&want_weight)
        .map(|(&a, &b)| ulps(a, b))
        .max()
        .unwrap_or(0);
    finding(
        failed,
        same_index && ids == want_ids && weight.len() == want_weight.len() && weight_ulps <= 1,
        format!(
            "{name}: interpolation rows {}, positions {}, weights at most {weight_ulps} ulp from the reference",
            if same_index { "equal" } else { "DIFFER" },
            if ids == want_ids { "equal" } else { "DIFFER" },
        ),
    );
    // The card's [n, 72] is the 36 angles twice.
    let mut counts = [0usize; 3];
    let mut worst = 0u64;
    for (got, want) in [(&cos, &want_cos), (&sin, &want_sin)] {
        if want.len() != n * HEAD_DIM {
            return Err(RuntimeError::Invalid(format!(
                "{name}: cos or sin of {} values",
                want.len()
            )));
        }
        for i in 0..n {
            for d in 0..HEAD_DIM {
                let u = ulps(got[i * ANGLES + d % ANGLES], want[i * HEAD_DIM + d]);
                counts[(u as usize).min(2)] += 1;
                worst = worst.max(u);
            }
        }
    }
    finding(
        failed,
        worst <= 1,
        format!(
            "{name}: cos and sin, {} equal, {} one ulp off, {} further (worst {worst} ulp)",
            counts[0], counts[1], counts[2]
        ),
    );

    // The rotation of the blocks on made-up q and k, against the host in float32, bit for bit.
    let rows = n.min(encoder.limits.rows).min(256);
    let qkv: Vec<u16> = (0..rows * 3 * HIDDEN)
        .map(|i| f32_to_bf16_rne(((i * 2_654_435_761usize) % 2001) as f32 / 250.0 - 4.0))
        .collect();
    let (q, k) = encoder.split_rows(&qkv)?;
    let (hc, hs) = encoder.host_rotary();
    let mut differ = 0usize;
    for r in 0..rows {
        for h in 0..HEADS {
            for (which, got) in [(0, &q), (1, &k)] {
                let src = &qkv[r * 3 * HIDDEN + which * HIDDEN + h * HEAD_DIM..][..HEAD_DIM];
                for d in 0..HEAD_DIM {
                    let x = bf16_to_f32(src[d]);
                    let half = if d < HEAD_DIM / 2 {
                        -bf16_to_f32(src[d + HEAD_DIM / 2])
                    } else {
                        bf16_to_f32(src[d - HEAD_DIM / 2])
                    };
                    let (c, s) = (hc[r * ANGLES + d % ANGLES], hs[r * ANGLES + d % ANGLES]);
                    let want = f32_to_bf16_rne(x * c + half * s);
                    differ += usize::from(got[(r * HEADS + h) * HEAD_DIM + d] != want);
                }
            }
        }
    }
    finding(
        failed,
        differ == 0,
        format!(
            "{name}: rotation of q and k on the card, {differ} of {} values differ from float32 on the host",
            rows * 2 * HIDDEN
        ),
    );
    Ok(())
}

fn add_bf16(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f32_to_bf16_rne(bf16_to_f32(x) + bf16_to_f32(y)))
        .collect()
}

/// Replays every image of `ref_dir` (or the one named). Ends with VISION_OK and returns true only
/// when every block of every image was compared and held, and every direct check held.
pub fn replay(
    weights: &Path,
    config: &Path,
    ref_dir: &Path,
    tolerance: &Path,
    options: &Options,
    summary: &mut Summary,
) -> Result<bool> {
    let tolerance: ToleranceFile = serde_json::from_slice(&fs::read(tolerance)?)?;
    let mut limits = BTreeMap::new();
    for part in PARTS {
        let limit = tolerance
            .blocks
            .get(part)
            .and_then(|b| b.limit.clone())
            .ok_or_else(|| {
                RuntimeError::Invalid(format!("the tolerance file has no limit for {part}"))
            })?;
        limits.insert(part, limit);
    }
    let mut folders: Vec<_> = fs::read_dir(ref_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("merger.safetensors").exists())
        .collect();
    folders.sort();
    if let Some(only) = options.image {
        folders.retain(|p| p.file_name().is_some_and(|n| n == only));
    }
    if folders.is_empty() {
        return Err(RuntimeError::Verification(format!(
            "no image to compare in {}",
            ref_dir.display()
        )));
    }
    let mut grids = Vec::new();
    for folder in &folders {
        let mut pixels = SavedTensors::open(&folder.join("pixels.safetensors"))?;
        let (_, g) = pixels.read_i64("grid_thw")?;
        grids.push([g[0] as usize, g[1] as usize, g[2] as usize]);
    }
    let most = grids
        .iter()
        .map(|g| g[1] * g[2])
        .max()
        .unwrap_or(64)
        .max(64);

    let ctx = CudaContext::new(options.gpu)?;
    let stream = ctx.new_stream()?;
    let mut sized = Limits::for_card(&stream, most)?;
    sized.rows = options.rows.unwrap_or(sized.rows);
    sized.queries = options.queries.unwrap_or(sized.queries);
    let free = ctx.mem_get_info()?.0;
    let mut encoder = Encoder::load(stream.clone(), weights, config, sized, true)?;
    let taken = free.saturating_sub(ctx.mem_get_info()?.0);
    println!(
        "LOADED {} tensors of {} bytes in a slab of {}; work {} bytes for {most} patches; the card gave {taken} bytes; limits {:?}",
        encoder.config.tensors().len(),
        encoder.weights().tensor_bytes,
        encoder.weights().card_bytes(),
        encoder.work_bytes(),
        encoder.limits
    );
    encoder.put_mistake(options.mistake);
    if let Some(m) = options.mistake {
        println!("MISTAKE {m:?} put in on purpose");
    }
    let never = AtomicBool::new(false);
    let mut failed = 0usize;
    direct_checks(&mut encoder, ref_dir, &mut failed)?;

    let mut worst: BTreeMap<&str, Worst> = BTreeMap::new();
    let mut incomplete = Vec::new();
    for (folder, &grid) in folders.iter().zip(&grids) {
        let name = folder
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let n = grid[1] * grid[2];
        let mut pixels = SavedTensors::open(&folder.join("pixels.safetensors"))?;
        let (shape, patches) = read_u8(&mut pixels, "patches_u8")?;
        if shape != [n as u64, PATCH_VALUES as u64] {
            return Err(RuntimeError::Invalid(format!(
                "{name}: patches {shape:?} for grid {grid:?}"
            )));
        }
        encoder.prepare(grid)?;
        let mut embed = SavedTensors::open(&folder.join("embed.safetensors"))?;
        table_checks(&mut encoder, &mut embed, &name, grid, &mut failed)?;

        let mut judge = |part: &'static str, got: &[u16], want: &[u16], at: String| -> Result<()> {
            let d = diff_bf16(got, want)?;
            summary.diff(part, &d);
            worst.entry(part).or_default().add(&d, &at);
            Ok(())
        };
        let (_, want) = embed.read_bf16("patch_embed")?;
        encoder.embed(Some(&patches), false, &never)?;
        judge("patch_embed", &encoder.hidden()?, &want, name.clone())?;
        let (_, want) = embed.read_bf16("pos_embed")?;
        encoder.zero_hidden()?;
        encoder.embed(None, true, &never)?;
        judge("pos_embed", &encoder.hidden()?, &want, name.clone())?;

        let mut saved = BTreeSet::new();
        for i in 0..encoder.config.depth {
            let path = folder.join(format!("block_{i:02}.safetensors"));
            if !path.exists() {
                continue;
            }
            saved.insert(i);
            let at = format!("{name} block {i}");
            let mut block = SavedTensors::open(&path)?;
            let (_, input) = block.read_bf16("in")?;
            let (_, norm1) = block.read_bf16("norm1")?;
            let (_, attn) = block.read_bf16("attn")?;
            let (_, norm2) = block.read_bf16("norm2")?;
            let (_, mlp) = block.read_bf16("mlp")?;
            let (_, out) = block.read_bf16("out")?;

            encoder.set_hidden(&input)?;
            encoder.norm_hidden(i, 1)?;
            judge("norm", &encoder.hidden()?, &norm1, format!("{at} norm1"))?;
            encoder.set_hidden(&add_bf16(&input, &attn))?;
            encoder.norm_hidden(i, 2)?;
            judge("norm", &encoder.hidden()?, &norm2, format!("{at} norm2"))?;

            encoder.set_hidden(&norm1)?;
            encoder.qkv(i, false, &never)?;
            encoder.attend(i, false, &never)?;
            judge("attn", &encoder.hidden()?, &attn, at.clone())?;

            encoder.set_hidden(&norm2)?;
            encoder.mlp(i, false, false, &never)?;
            judge("mlp", &encoder.hidden()?, &mlp, at.clone())?;

            encoder.set_hidden(&input)?;
            encoder.block(i, &never)?;
            judge("block", &encoder.hidden()?, &out, at)?;
        }
        let all: BTreeSet<usize> = (0..encoder.config.depth).collect();
        let some: BTreeSet<usize> = SOME_BLOCKS.into_iter().collect();
        if !(saved == all || (n > SAVE_ALL_MOST && saved == some)) {
            incomplete.push(format!("{name}: blocks {saved:?}"));
        }
        let mut merger = SavedTensors::open(&folder.join("merger.safetensors"))?;
        let (_, input) = merger.read_bf16("in")?;
        let (_, want) = merger.read_bf16("out")?;
        encoder.set_hidden(&input)?;
        encoder.merge(&never)?;
        judge("merger", &encoder.output()?, &want, name.clone())?;

        let image = Image {
            grid,
            patches: &patches,
        };
        let mut whole = vec![0u16; image.tokens() * encoder.config.out_hidden_size];
        let began = Instant::now();
        if encoder.encode(&image, &mut whole, &never)? != Encoded::Done {
            return Err(RuntimeError::Invalid(
                "the encoder stopped without being asked".into(),
            ));
        }
        let seconds = began.elapsed().as_secs_f64();
        let d = diff_bf16(&whole, &want)?;
        summary.diff("whole encoder (no limit)", &d);
        let (attention, product) = (encoder.time_attention(0)?, encoder.time_product()?);
        println!(
            "WHOLE {name} grid {grid:?} {n} patches: rel_l2 {:.6} peak {:.6} (no limit), {seconds:.3} s; \
             one attention launch {attention:.2} ms, fc1 of a row step {product:.2} ms",
            d.rel_l2, d.peak
        );
    }

    let mut over = 0usize;
    for part in PARTS {
        let limit = &limits[part];
        let Some(w) = worst.get(part) else {
            println!("PART {part:12} NOT COMPARED");
            over += 1;
            continue;
        };
        let bad = w.rel > limit.rel_l2 || w.peak > limit.max_abs_over_max_ref;
        over += usize::from(bad);
        println!(
            "PART {part:12} cases {:4} rel_l2 {:.6} at {} | peak {:.6} at {} | limit {:.6} / {:.6} {}",
            w.cases,
            w.rel,
            w.rel_at,
            w.peak,
            w.peak_at,
            limit.rel_l2,
            limit.max_abs_over_max_ref,
            if bad { "OVER" } else { "ok" }
        );
    }
    for line in &incomplete {
        println!("INCOMPLETE {line}");
    }
    ctx.check_err()?;
    let cases: usize = worst.values().map(|w| w.cases).sum();
    if over == 0 && failed == 0 && incomplete.is_empty() {
        println!("VISION_OK images={} cases={cases}", folders.len());
        Ok(true)
    } else {
        println!(
            "VISION_FAILED images={} cases={cases} parts_over={over} checks_failed={failed} incomplete={}",
            folders.len(),
            incomplete.len()
        );
        Ok(false)
    }
}
