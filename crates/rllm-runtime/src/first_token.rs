//! Qwen4 text operators and reference replay for the first-token path.
use crate::workspace::{self, Scratch};
use crate::{
    Result, RuntimeError,
    gemm::{Bf16Gemm, Reduction},
    kernels::runtime_ptx,
    replay::{BlockLimit, RunReport, ToleranceFile, diff_bf16},
    replay_images::{ReplayOptions, Variants},
    step::Step,
    weights::ReplayWindows,
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
    PushKernelArg,
};
use rllm_checkpoint::{
    manifest::{Identity, Manifest},
    safetensors::SavedTensors,
};
use rllm_cuda::GpuDeviceInfo;
use rllm_text::sampler::{Random, Sampling};
use std::{fs, path::Path, sync::Arc};

type Buffer = CudaSlice<u16>;
pub struct TextOps {
    stream: Arc<CudaStream>,
    embed: CudaFunction,
    embed_one: CudaFunction,
    embed_step: CudaFunction,
    rms: CudaFunction,
    rms_warp32: CudaFunction,
    silu: CudaFunction,
    mean: CudaFunction,
    vocab_max_part: CudaFunction,
    vocab_max_final: CudaFunction,
    vocab_filter: CudaFunction,
    vocab_filter_step: CudaFunction,
    gemm: Bf16Gemm,
}

pub(crate) fn dim(n: usize) -> Result<u32> {
    u32::try_from(n)
        .ok()
        .filter(|&v| v > 0 && v <= i32::MAX as u32)
        .ok_or_else(|| RuntimeError::Invalid(format!("invalid CUDA dimension {n}")))
}

pub(crate) fn rows(len: usize, width: usize) -> Result<usize> {
    if width == 0 || len == 0 || !len.is_multiple_of(width) {
        return Err(RuntimeError::Invalid(format!(
            "cannot form rows of width {width} from {len} elements"
        )));
    }
    Ok(len / width)
}

fn ids_for_vocab(ids: &[i64], vocab: usize) -> Result<Vec<u32>> {
    dim(ids.len())?;
    ids.iter()
        .map(|&id| {
            u32::try_from(id)
                .ok()
                .filter(|&i| (i as usize) < vocab)
                .ok_or_else(|| {
                    RuntimeError::Invalid(format!("token {id} outside vocabulary {vocab}"))
                })
        })
        .collect()
}

impl TextOps {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self> {
        let ctx = stream.context();
        let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let module = ctx.load_module(runtime_ptx(info.compute_capability)?)?;
        Ok(Self {
            embed: module.load_function("embed_rows")?,
            embed_one: module.load_function("embed_one_repeat4")?,
            embed_step: module.load_function("embed_step_rows")?,
            rms: module.load_function("qwen_rms")?,
            rms_warp32: module.load_function("qwen_rms_warp32")?,
            silu: module.load_function("mix_silu")?,
            mean: module.load_function("mix_mean")?,
            vocab_max_part: module.load_function("vocab_max_part_bf16")?,
            vocab_max_final: module.load_function("vocab_max_final")?,
            vocab_filter: module.load_function("vocab_filter_min_p_bf16")?,
            vocab_filter_step: module.load_function("vocab_filter_step_rows")?,
            gemm: Bf16Gemm::new(stream.clone())?,
            stream,
        })
    }

    pub(crate) fn check_vocab(&self, table: &Buffer, ids: &[u32], hidden: usize) -> Result<()> {
        let vocab = rows(table.len(), hidden)?;
        for &id in ids {
            if (id as usize) >= vocab {
                return Err(RuntimeError::Invalid(format!(
                    "token {id} outside vocabulary {vocab}"
                )));
            }
        }
        Ok(())
    }

    /// Embed `num_rows` pre-validated token IDs already residing on the device.
    pub(crate) fn embedding_device_ids(
        &self,
        table: &Buffer,
        ids_dev: CudaView<'_, u32>,
        num_rows: usize,
        hidden: usize,
    ) -> Result<Scratch<u16>> {
        let _vocab = rows(table.len(), hidden)?;
        let width = dim(hidden)?;
        let mut out = workspace::uninit::<u16>(&self.stream, num_rows * hidden)?;
        let mut launch = self.stream.launch_builder(&self.embed);
        launch.arg(table).arg(&ids_dev).arg(&mut out).arg(&width);
        // SAFETY: caller validated all `num_rows` token IDs in `ids_dev` against `vocab`.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (dim(num_rows)?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(out)
    }

    pub fn embedding(&self, table: &Buffer, ids: &[i64], hidden: usize) -> Result<Scratch<u16>> {
        let vocab = rows(table.len(), hidden)?;
        if ids.len() == 4 && ids[0] == ids[1] && ids[1] == ids[2] && ids[2] == ids[3] {
            let id = u32::try_from(ids[0])
                .ok()
                .filter(|&i| (i as usize) < vocab)
                .ok_or_else(|| {
                    RuntimeError::Invalid(format!("token {} outside vocabulary {vocab}", ids[0]))
                })?;
            let width = dim(hidden)?;
            let mut out = workspace::uninit::<u16>(&self.stream, 4 * hidden)?;
            let mut launch = self.stream.launch_builder(&self.embed_one);
            launch.arg(table).arg(&id).arg(&mut out).arg(&width);
            // SAFETY: four blocks copy row `id` of validated `width` elements into `[4, width]`.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (4, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            return Ok(out);
        }
        let tokens = ids_for_vocab(ids, vocab)?;
        let width = dim(hidden)?;
        let ids_dev = workspace::upload(&self.stream, &tokens)?;
        let mut out = workspace::uninit::<u16>(&self.stream, tokens.len() * hidden)?;
        let mut launch = self.stream.launch_builder(&self.embed);
        launch.arg(table).arg(&ids_dev).arg(&mut out).arg(&width);
        // SAFETY: one block per validated row ID, with width elements per output row.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (dim(tokens.len())?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(out)
    }

    /// Writes rows of image vectors over the embedding `x` of a chunk of `n` tokens, in all four
    /// residual streams of each token. `pieces` are those of [`crate::prompt_image::image_rows`]:
    /// the token of the first row, and the rows.
    pub(crate) fn put_image_rows(
        &self,
        pieces: &[(usize, &[u16])],
        n: usize,
        x: &mut Scratch<u16>,
    ) -> Result<()> {
        const W: usize = crate::prompt_image::IMAGE_VECTOR_WIDTH;
        if x.len() != n * 4 * W {
            return Err(RuntimeError::Invalid(format!(
                "{} embedding values are no rows of {n} tokens",
                x.len()
            )));
        }
        for &(at, rows) in pieces {
            let count = rows.len() / W;
            if rows.len() % W != 0 || at + count > n {
                return Err(RuntimeError::Invalid(format!(
                    "{} image values at token {at} do not fit a chunk of {n} tokens",
                    rows.len()
                )));
            }
            // The rows as a table of their own, read by the embedding kernel four times each.
            let table = workspace::upload(&self.stream, rows)?;
            let ids: Vec<i64> = (0..count as i64).flat_map(|row| [row; 4]).collect();
            let four = self.embedding(&table, &ids, W)?;
            let to = &mut x.write().slice_mut(at * 4 * W..(at + count) * 4 * W);
            self.stream.memcpy_dtod(&*four, to)?;
        }
        Ok(())
    }

    /// The embedding of every row of a decode step, once per residual stream.
    pub(crate) fn embedding_rows(
        &self,
        table: &Buffer,
        step: &Step<'_>,
        hidden: usize,
    ) -> Result<Scratch<u16>> {
        let _vocab = rows(table.len(), hidden)?;
        let width = dim(hidden)?;
        let mut out = workspace::uninit::<u16>(&self.stream, step.rows * 4 * hidden)?;
        let mut launch = self.stream.launch_builder(&self.embed_step);
        let input = step.input();
        launch.arg(table).arg(&input).arg(&mut out).arg(&width);
        // SAFETY: the caller checked every token ID against the vocabulary. Four blocks per row
        // copy `width` elements each.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (4, dim(step.rows)?, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(out)
    }

    /// Standard Qwen4 RMSNorm uses 1+w. The optional sigmoid gate selects the
    /// DeltaNet variant, which rounds the normalized input and product to BF16.
    pub fn rms_norm(
        &self,
        x: &Buffer,
        w: &Buffer,
        group: usize,
        eps: f32,
        gate: Option<&Buffer>,
    ) -> Result<Scratch<u16>> {
        let mut out = workspace::uninit::<u16>(&self.stream, x.len())?;
        self.rms_norm_into_on(&self.stream, x, w, out.write(), group, eps, gate)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rms_norm_into_on(
        &self,
        stream: &CudaStream,
        x: &Buffer,
        w: &Buffer,
        out: &mut Buffer,
        group: usize,
        eps: f32,
        gate: Option<&Buffer>,
    ) -> Result<()> {
        self.rms_norm_alike(stream, x, w, out, group, eps, gate, 1)
    }

    /// RMSNorm of `alike` rows, each with the arithmetic of a row of its own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rms_norm_rows(
        &self,
        stream: &CudaStream,
        x: &Buffer,
        w: &Buffer,
        out: &mut Buffer,
        group: usize,
        eps: f32,
        alike: usize,
    ) -> Result<()> {
        self.rms_norm_alike(stream, x, w, out, group, eps, None, alike)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_alike(
        &self,
        stream: &CudaStream,
        x: &Buffer,
        w: &Buffer,
        out: &mut Buffer,
        group: usize,
        eps: f32,
        gate: Option<&Buffer>,
        alike: usize,
    ) -> Result<()> {
        rows(x.len(), w.len())?;
        rows(w.len(), group)?;
        if out.len() != x.len() {
            return Err(RuntimeError::Invalid(
                "RMSNorm output length mismatch".into(),
            ));
        }
        if !group.is_power_of_two()
            || group < 128
            || !eps.is_finite()
            || eps <= 0.
            || gate.is_some_and(|g| g.len() != x.len() || group != w.len())
        {
            return Err(RuntimeError::Invalid(
                "invalid RMSNorm group, epsilon or gate".into(),
            ));
        }
        let groups = dim(x.len() / group)?;
        let width = dim(w.len())?;
        let group = dim(group)?;
        // Mirror the reference's 512-thread tile with up to 16 rows.
        // The lane count controls the order of FP32 additions.
        let tile = (groups / dim(alike)?).clamp(1, 16);
        let threads = (group / 4).min(512 / (1 << tile.ilog2()));
        let gated = i32::from(gate.is_some());
        if threads == 32 {
            let mut launch = stream.launch_builder(&self.rms_warp32);
            launch
                .arg(x)
                .arg(w)
                .arg(gate.unwrap_or(x))
                .arg(out)
                .arg(&groups)
                .arg(&width)
                .arg(&group)
                .arg(&eps)
                .arg(&gated);
            // SAFETY: exact groups of four with 8 warps per CTA, checked weight and gate lengths.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (groups.div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            return Ok(());
        }
        let mut launch = stream.launch_builder(&self.rms);
        launch
            .arg(x)
            .arg(w)
            .arg(gate.unwrap_or(x))
            .arg(out)
            .arg(&width)
            .arg(&group)
            .arg(&eps)
            .arg(&gated);
        // SAFETY: exact groups of four, at most 512 lanes, checked weight and gate lengths.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (groups, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Logits of every row of a decode step.
    pub(crate) fn lm_head_rows(
        &mut self,
        x: &Buffer,
        weight: &Buffer,
        hidden: usize,
        out: &mut Buffer,
    ) -> Result<()> {
        let (m, n) = (rows(x.len(), hidden)?, rows(weight.len(), hidden)?);
        self.gemm.matmul_rows(x, weight, out, m, n, hidden)
    }

    pub fn lm_head(&mut self, x: &Buffer, weight: &Buffer, hidden: usize) -> Result<Scratch<u16>> {
        let m = rows(x.len(), hidden)?;
        let n = rows(weight.len(), hidden)?;
        dim(m)?;
        dim(n)?;
        dim(hidden)?;
        let mut out = workspace::uninit::<u16>(&self.stream, m * n)?;
        self.gemm.matmul_nt(x, weight, out.write(), m, n, hidden)?;
        Ok(out)
    }

    /// `final_mixer` with the GEMV of a single row for each row.
    pub(crate) fn final_mixer_rows(
        &mut self,
        x: &Buffer,
        down: &Buffer,
        up: &Buffer,
    ) -> Result<Scratch<u16>> {
        const WIDTH: usize = 4 * 2048;
        let m = rows(x.len(), WIDTH)?;
        let rank = rows(down.len(), WIDTH)?;
        if up.len() != down.len() {
            return Err(RuntimeError::Invalid("mixer weight shape mismatch".into()));
        }
        let mut v = workspace::uninit::<u16>(&self.stream, m * rank)?;
        self.gemm.matmul_rows(x, down, v.write(), m, rank, WIDTH)?;
        self.silu(&mut v, 4)?;
        let mut logits = workspace::uninit::<u16>(&self.stream, x.len())?;
        self.gemm
            .matmul_rows(&v, up, logits.write(), m, WIDTH, rank)?;
        self.mean(x, &logits, 2048, 4)
    }

    fn silu(&self, v: &mut Scratch<u16>, streams: usize) -> Result<()> {
        let (count, streams) = (dim(v.len())?, dim(streams)?);
        let mut launch = self.stream.launch_builder(&self.silu);
        launch.arg(v).arg(&count).arg(&streams);
        // SAFETY: kernel bounds each write by the length of v.
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(count))?;
        }
        Ok(())
    }

    /// The mean of the streams of `x`, weighted by `logits`.
    fn mean(
        &self,
        x: &Buffer,
        logits: &Buffer,
        hidden: usize,
        streams: usize,
    ) -> Result<Scratch<u16>> {
        let count = dim(x.len() / streams)?;
        let (h, channels) = (dim(hidden)?, dim(streams)?);
        let mut out = workspace::uninit::<u16>(&self.stream, x.len() / streams)?;
        let mut launch = self.stream.launch_builder(&self.mean);
        launch
            .arg(x)
            .arg(logits)
            .arg(&mut out)
            .arg(&h)
            .arg(&channels)
            .arg(&count);
        // SAFETY: both operands hold count * channels elements.
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(count))?;
        }
        Ok(out)
    }

    /// Collapse the normalized residual streams after the final decoder layer.
    pub fn final_mixer(
        &mut self,
        x: &Buffer,
        down: &Buffer,
        up: &Buffer,
        hidden: usize,
        streams: usize,
    ) -> Result<Scratch<u16>> {
        let width = hidden * streams;
        let m = rows(x.len(), width)?;
        let rank = rows(down.len(), width)?;
        if up.len() != down.len() {
            return Err(RuntimeError::Invalid("mixer weight shape mismatch".into()));
        }
        let mut v = workspace::uninit::<u16>(&self.stream, m * rank)?;
        // The reference down projection uses cuBLASLt's default split-K
        // policy. Forcing FP32 partial sums here changes BF16 mixer inputs.
        self.gemm.matmul_with_reduction(
            x,
            down,
            v.write(),
            m,
            rank,
            width,
            Reduction::LibraryDefault,
        )?;
        self.silu(&mut v, streams)?;
        let mut logits = workspace::uninit::<u16>(&self.stream, x.len())?;
        self.gemm
            .matmul_nt(&v, up, logits.write(), m, width, rank)?;
        self.mean(x, &logits, hidden, streams)
    }

    /// Sample one token from a single BF16 vocabulary row directly on GPU.
    /// Falls back to host copy only if `min_p == 0` or more than 256 tokens pass `min_p`.
    pub fn sample_row(
        &self,
        logits: CudaView<'_, u16>,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        sampling.check().map_err(|e| RuntimeError::Invalid(e.0))?;
        let vocab = dim(logits.len())?;
        const MAX_PARTS: u32 = 128;
        let mut part = workspace::uninit::<u32>(&self.stream, MAX_PARTS as usize * 3)?;
        if sampling.temperature == 0.0 {
            let mut meta = workspace::uninit::<u32>(&self.stream, 4)?;
            let mut part_launch = self.stream.launch_builder(&self.vocab_max_part);
            part_launch.arg(&logits).arg(&vocab).arg(part.write());
            // SAFETY: 128-CTA x 256-thread phase-1 writes 128 triples into `part`.
            unsafe {
                part_launch.launch(LaunchConfig {
                    grid_dim: (MAX_PARTS, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            let mut final_launch = self.stream.launch_builder(&self.vocab_max_final);
            final_launch
                .arg(&part)
                .arg(&MAX_PARTS)
                .arg(meta.write())
                .arg(&0u32);
            // SAFETY: single 128-thread block reduces 128 partial triples into 4 u32 words.
            unsafe {
                final_launch.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            let host = self.stream.clone_dtoh(&meta)?;
            if host[2] != 0 {
                return Err(RuntimeError::Invalid(
                    "logits are empty or not finite".into(),
                ));
            }
            return Ok(host[1]);
        }
        if sampling.min_p > 0.0 {
            const MAX_OUT: usize = 256;
            let temperature = sampling.temperature.max(0.01);
            let ln_min_p = sampling.min_p.ln();
            let max_out = MAX_OUT as u32;
            let mut buf = workspace::uninit::<u32>(&self.stream, 4 + 2 * MAX_OUT)?;
            let mut part_launch = self.stream.launch_builder(&self.vocab_max_part);
            part_launch.arg(&logits).arg(&vocab).arg(part.write());
            // SAFETY: 128-CTA x 256-thread phase-1 writes 128 triples into `part`.
            unsafe {
                part_launch.launch(LaunchConfig {
                    grid_dim: (MAX_PARTS, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            let mut final_launch = self.stream.launch_builder(&self.vocab_max_final);
            final_launch
                .arg(&part)
                .arg(&MAX_PARTS)
                .arg(buf.write())
                .arg(&0u32);
            // SAFETY: writes `buf[0..4]` including `kept_count = 0`.
            unsafe {
                final_launch.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            let mut filter_launch = self.stream.launch_builder(&self.vocab_filter);
            filter_launch
                .arg(&logits)
                .arg(&vocab)
                .arg(buf.write())
                .arg(&temperature)
                .arg(&ln_min_p)
                .arg(&max_out);
            // SAFETY: reads `buf[0..4]` and writes bounded candidates within `buf[4..4 + 2 * MAX_OUT]`.
            unsafe {
                filter_launch.launch(LaunchConfig {
                    grid_dim: (128, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            let host = self.stream.clone_dtoh(&buf)?;
            if host[2] != 0 {
                return Err(RuntimeError::Invalid(
                    "logits are empty or not finite".into(),
                ));
            }
            let kept_count = host[3] as usize;
            if kept_count <= MAX_OUT {
                let best_scaled = f32::from_bits(host[0]) / temperature;
                let kept: Vec<(u32, f32)> = (0..kept_count)
                    .map(|i| (host[4 + i], f32::from_bits(host[4 + MAX_OUT + i])))
                    .collect();
                return sampling
                    .draw_from_scaled_candidates(best_scaled, kept, random)
                    .map_err(|e| RuntimeError::Invalid(e.0));
            }
        }
        let full = self.stream.clone_dtoh(&logits)?;
        let x: Vec<f32> = full
            .iter()
            .map(|&v| rllm_checkpoint::fp8::bf16_to_f32(v))
            .collect();
        sampling
            .draw(&x, random)
            .map_err(|e| RuntimeError::Invalid(e.0))
    }

    /// Writes `SAMPLE_WORDS` per row of a decode step: the best logit, its token, the count of
    /// non-finite logits, then the number, tokens and scaled logits of what passes min-p.
    pub(crate) fn sample_rows(
        &self,
        logits: CudaView<'_, u16>,
        step: &Step<'_>,
        out: &mut CudaSlice<u32>,
    ) -> Result<()> {
        let grid = dim(step.rows)?;
        let vocab = dim(rows(logits.len(), step.rows)?)?;
        if out.len() < step.rows * SAMPLE_WORDS {
            return Err(RuntimeError::Invalid(
                "sample output buffer too small".into(),
            ));
        }
        self.best_rows(&logits, step.rows, SAMPLE_WORDS, &mut out.slice_mut(..))?;
        let (kept, input) = (SAMPLE_KEPT as u32, step.input());
        let mut filter = self.stream.launch_builder(&self.vocab_filter_step);
        filter
            .arg(&logits)
            .arg(&vocab)
            .arg(&mut *out)
            .arg(&input)
            .arg(&kept);
        // SAFETY: reads and counts in the four words of a row, and writes at most `kept` pairs
        // after them.
        unsafe {
            filter.launch(LaunchConfig {
                grid_dim: (PARTS, grid, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Writes four words for each of `n` rows of logits, `stride` words apart: the best logit, its
    /// token, the count of non-finite logits, and 0. Of several alike the first token is the best.
    pub(crate) fn best_rows(
        &self,
        logits: &CudaView<'_, u16>,
        n: usize,
        stride: usize,
        out: &mut CudaViewMut<'_, u32>,
    ) -> Result<()> {
        let (grid, vocab) = (dim(n)?, dim(rows(logits.len(), n)?)?);
        if stride < BEST_WORDS || out.len() < n * stride {
            return Err(RuntimeError::Invalid(
                "sample output buffer too small".into(),
            ));
        }
        let stride = dim(stride)?;
        let mut part = workspace::uninit::<u32>(&self.stream, n * PARTS as usize * 3)?;
        let mut max = self.stream.launch_builder(&self.vocab_max_part);
        max.arg(logits).arg(&vocab).arg(part.write());
        // SAFETY: 128 blocks per row write three words each.
        unsafe {
            max.launch(LaunchConfig {
                grid_dim: (PARTS, grid, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let mut last = self.stream.launch_builder(&self.vocab_max_final);
        last.arg(&part).arg(&PARTS).arg(out).arg(&stride);
        // SAFETY: one block per row writes its first four words.
        unsafe {
            last.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }
}

/// Blocks that look for the best logit of a row together.
const PARTS: u32 = 128;
/// Words that `best_rows` writes for a row.
pub(crate) const BEST_WORDS: usize = 4;
/// Tokens per row that `sample_rows` can return.
pub(crate) const SAMPLE_KEPT: usize = 256;
pub(crate) const SAMPLE_WORDS: usize = 4 + 2 * SAMPLE_KEPT;

#[derive(Default)]
pub(crate) struct Metrics {
    rel: f64,
    peak: f64,
    cases: usize,
}
impl Metrics {
    pub(crate) fn check(
        &mut self,
        label: &str,
        actual: &[u16],
        expected: &[u16],
        limit: &BlockLimit,
    ) -> Result<()> {
        self.record(label, diff_bf16(actual, expected)?, limit)
    }
    pub(crate) fn record(
        &mut self,
        label: &str,
        d: crate::replay::DiffMetrics,
        limit: &BlockLimit,
    ) -> Result<()> {
        if d.rel_l2 > limit.rel_l2 || d.peak > limit.max_abs_over_max_ref {
            return Err(RuntimeError::Verification(format!(
                "{label}: {d:?} exceeds {limit:?}"
            )));
        }
        self.rel = self.rel.max(d.rel_l2);
        self.peak = self.peak.max(d.peak);
        self.cases += 1;
        Ok(())
    }
    pub(crate) fn report(&self, summary: &mut crate::summary::Summary, name: &str) {
        summary.add(name, self.cases, self.rel, self.peak);
        println!(
            "{name} cases={} rel_l2={:.10} peak={:.10}",
            self.cases, self.rel, self.peak
        );
    }
}

pub(crate) fn exact(label: &str, actual: &[u16], expected: &[u16]) -> Result<()> {
    if actual != expected {
        let first = actual.iter().zip(expected).position(|(a, b)| a != b);
        return Err(RuntimeError::Verification(format!(
            "{label}: BF16 mismatch at {first:?}, {:?}",
            diff_bf16(actual, expected)?
        )));
    }
    Ok(())
}

/// Room for a prompt that is longer than the workspace of a replay window was planned for.
pub(crate) fn room_for(tokens: usize) -> Option<workspace::Guard> {
    (tokens > 128).then(workspace::outside)
}

pub fn replay_text(
    ckpt: &Path,
    reference: &Path,
    gpu: usize,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    replay_text_with(ckpt, reference, gpu, &ReplayOptions::default(), summary)
}

/// As [`replay_text`], for what `options` ask for. The embedding of a prompt with images is what
/// the model makes of it, vectors in place. After such a prompt the token of the last layer is
/// judged where the reference is not near a tie.
pub fn replay_text_with(
    ckpt: &Path,
    reference: &Path,
    gpu: usize,
    options: &ReplayOptions<'_>,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    let (cfg, manifest) = Manifest::read(ckpt, Identity::default())?;
    let t = &cfg.text_config;
    let hidden = t.hidden_size as usize;
    let eps = t
        .rms_norm_eps
        .ok_or_else(|| RuntimeError::Invalid("missing rms_norm_eps".into()))?;
    if t.output_gate_type.as_deref() != Some("sigmoid") {
        return Err(RuntimeError::Invalid(
            "expected sigmoid RMSNorm gate".into(),
        ));
    }
    let run: RunReport = serde_json::from_slice(&fs::read(reference.join("run.json"))?)?;
    if run.run.layers != t.num_hidden_layers || run.run.prompts.is_empty() {
        return Err(RuntimeError::Invalid("incomplete reference".into()));
    }
    let prompts = options.prompts(run)?;
    let layers = options.layers(t.num_hidden_layers)?;
    let tol: ToleranceFile = serde_json::from_slice(&fs::read(reference.join("tolerance.json"))?)?;
    let limit = |key: &str| {
        tol.blocks
            .get(key)
            .and_then(|b| b.limit.as_ref())
            .ok_or_else(|| RuntimeError::Invalid(format!("missing {key} limit")))
    };
    let lm_limit = limit("lm_head.out")?;
    let mix_limit = limit("final_mixer.out")?;
    let ctx = CudaContext::new(gpu)?;
    println!("GPU {}", GpuDeviceInfo::probe(&ctx, gpu)?.name);
    let stream = ctx.new_stream()?;
    let mut ops = TextOps::new(stream.clone())?;
    let mut windows = ReplayWindows::new(ckpt, &manifest, &stream);
    let pool = windows.layer(0)?;
    let workspace = crate::workspace::Workspace::new(&pool)?;
    let _guard = workspace.enter();
    let weight = |name: &str| pool.bf16(name);
    let table = weight("model.language_model.embed_tokens.weight")?;
    let head = weight("lm_head.weight")?;
    let mixer = "hyper_connection_mixer";
    let mix_w = |name: &str| weight(&format!("model.language_model.{mixer}.{name}.weight"));
    let down = mix_w("input_mix_weight_down")?;
    let up = mix_w("input_mix_weight_up")?;
    let norm = mix_w("hc_norm")?;
    let mut tokens = 0;
    let mut lm = Metrics::default();
    let mut mixed = Metrics::default();
    let mut chained = Metrics::default();
    let mut norm_cases = 0;
    let mut gated_cases = 0;
    let mut predictions = 0;
    let vocab = t.vocab_size as usize;
    for prompt in &prompts {
        let images = options.images(prompt)?;
        let _room = room_for(prompt.ids.len());
        for step in ["prefill", "decode"] {
            let dir = reference.join(&prompt.name).join(step);
            let label = format!("{} {step}", prompt.name);
            let mut inputs = SavedTensors::open(&dir.join("inputs.safetensors"))?;
            let (_, ids) = inputs.read_i64("input_ids")?;
            if (step == "prefill" && ids != prompt.ids) || (step == "decode" && ids.len() != 1) {
                return Err(RuntimeError::Verification(format!(
                    "{label} unexpected input IDs"
                )));
            }
            let (_, emb) = inputs.read_bf16("embeds")?;
            let name = format!("{label} embedding");
            if images.is_empty() {
                let got = ops.embedding(&table, &ids, hidden)?;
                exact(&name, &stream.clone_dtoh(&got)?, &emb)?;
            } else {
                // In all four streams, as the model reads it.
                let four: Vec<_> = ids.iter().flat_map(|&id| [id; 4]).collect();
                let mut got = ops.embedding(&table, &four, hidden)?;
                let past = if step == "prefill" {
                    0
                } else {
                    prompt.ids.len()
                };
                let pieces = crate::prompt_image::image_rows(&images, past, ids.len());
                ops.put_image_rows(&pieces, ids.len(), &mut got)?;
                let want: Vec<u16> = emb.chunks(hidden).flat_map(|row| row.repeat(4)).collect();
                exact(&name, &stream.clone_dtoh(&got)?, &want)?;
            }
            tokens += ids.len();
            let mut last = SavedTensors::open(&dir.join("final.safetensors"))?;
            let (_, want_hidden) = last.read_bf16("last_hidden")?;
            let (_, logits) = last.read_bf16("logits")?;
            if logits.len() != ids.len() * vocab || want_hidden.len() != ids.len() * hidden {
                return Err(RuntimeError::Invalid(format!(
                    "{label} invalid final shape"
                )));
            }
            let saved = stream.clone_htod(&want_hidden)?;
            let direct = ops.lm_head(&saved, &head, hidden)?;
            lm.check(
                &format!("{label} lm_head"),
                &stream.clone_dtoh(&direct)?,
                &logits,
                lm_limit,
            )?;
            drop(direct);
            let idx = t.num_hidden_layers - 1;
            let mut layer = SavedTensors::open(&dir.join(format!("layer_{idx:02}.safetensors")))?;
            let (_, input) = layer.read_bf16(&format!("layers.{idx}.out"))?;
            let x = stream.clone_htod(&input)?;
            let normalized = ops.rms_norm(&x, &norm, hidden, eps, None)?;
            exact(
                &format!("{label} mixer norm"),
                &stream.clone_dtoh(&normalized)?,
                &last.read_bf16("hyper_connection_mixer.hc_norm.out")?.1,
            )?;
            norm_cases += 1;
            let y = ops.final_mixer(&normalized, &down, &up, hidden, t.hc_count as usize)?;
            mixed.check(
                &format!("{label} mixer"),
                &stream.clone_dtoh(&y)?,
                &want_hidden,
                mix_limit,
            )?;
            let out = ops.lm_head(&y, &head, hidden)?;
            let actual = stream.clone_dtoh(&out)?;
            chained.check(
                &format!("{label} layer {idx} to logits"),
                &actual,
                &logits,
                lm_limit,
            )?;
            let argmax = |values: &[u16]| {
                let row = &values[values.len() - vocab..];
                (1..vocab).fold(0, |best, i| {
                    if rllm_checkpoint::fp8::bf16_to_f32(row[i])
                        > rllm_checkpoint::fp8::bf16_to_f32(row[best])
                    {
                        i
                    } else {
                        best
                    }
                })
            };
            if argmax(&actual) == argmax(&logits) {
                predictions += 1;
            } else if !images.is_empty()
                && Variants::read(reference)?.choice(&prompt.name, step)?.clear == Some(false)
            {
                println!("{label} another top token, NEAR_TIE: not judged");
            } else {
                return Err(RuntimeError::Verification(format!(
                    "{label} wrong top token"
                )));
            }
        }
    }
    println!("EMBED_OK tokens={tokens} values={}", tokens * hidden);
    lm.report(summary, "LM_HEAD_OK");
    mixed.report(summary, "MIXER_OK");
    chained.report(summary, "LAYER_TO_LOGITS_OK");
    println!("ARGMAX_OK cases={predictions} logits={}", tokens * vocab);
    drop((table, head, down, up, norm, _guard, workspace, pool));
    for i in layers {
        let prefix = format!("model.language_model.layers.{i}.");
        let layer = windows.layer(i)?;
        let workspace = crate::workspace::Workspace::new(&layer)?;
        let _guard = workspace.enter();
        let mut norms = Vec::new();
        for entry in manifest.text().filter(|e| {
            e.layer == Some(i) && e.name.contains("norm") && e.name.ends_with(".weight")
        }) {
            let key = entry
                .name
                .strip_prefix(&prefix)
                .and_then(|s| s.strip_suffix(".weight"))
                .ok_or_else(|| RuntimeError::Invalid(entry.name.clone()))?;
            norms.push((format!("layers.{i}.{key}"), layer.bf16(&entry.name)?));
        }
        if norms.is_empty() {
            return Err(RuntimeError::Invalid(format!("no norm weights layer {i}")));
        }
        for prompt in &prompts {
            let _room = room_for(prompt.ids.len());
            for step in ["prefill", "decode"] {
                let mut file = SavedTensors::open(
                    &reference
                        .join(&prompt.name)
                        .join(step)
                        .join(format!("layer_{i:02}.safetensors")),
                )?;
                for (key, w) in &norms {
                    let (shape, input) = file.read_bf16(&format!("{key}.in.0"))?;
                    if shape.last().copied() != Some(w.len() as u64) {
                        return Err(RuntimeError::Invalid(format!("{key} shape {shape:?}")));
                    }
                    let x = stream.clone_htod(&input)?;
                    let gate = if key.ends_with(".linear_attn.norm") {
                        gated_cases += 1;
                        Some(stream.clone_htod(&file.read_bf16(&format!("{key}.in.1"))?.1)?)
                    } else {
                        None
                    };
                    let group = if key.ends_with(".hc_norm") || key.contains(".ple.") {
                        hidden
                    } else {
                        w.len()
                    };
                    let y = ops.rms_norm(&x, w, group, eps, gate.as_ref())?;
                    let (_, want) = file.read_bf16(&format!("{key}.out"))?;
                    exact(
                        &format!("{} {step} {key}", prompt.name),
                        &stream.clone_dtoh(&y)?,
                        &want,
                    )?;
                    norm_cases += 1;
                }
            }
        }
    }
    ctx.check_err()?;
    summary.exact("embedding", tokens);
    summary.exact("argmax", predictions);
    summary.exact("norm", norm_cases);
    summary.exact("gated_norm", gated_cases);
    println!("RMSNORM_OK cases={norm_cases} gated={gated_cases}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;

    #[test]
    fn ids_are_checked_before_upload() {
        assert_eq!(ids_for_vocab(&[2, 0, 2], 3).unwrap(), [2, 0, 2]);
        for ids in [&[][..], &[-1], &[3], &[i64::MAX]] {
            assert!(ids_for_vocab(ids, 3).is_err());
        }
        assert!(rows(128, 0).is_err());
        assert!(rows(257, 128).is_err());
    }

    #[test]
    fn both_error_limits_are_required() {
        let mut metrics = Metrics::default();
        let mut limit = BlockLimit {
            rel_l2: 0.,
            max_abs_over_max_ref: 1.,
        };
        let x = [bf(1.)];
        let y = [bf(1.5)];
        assert!(metrics.check("relative", &x, &y, &limit).is_err());
        limit.rel_l2 = 1.;
        limit.max_abs_over_max_ref = 0.;
        assert!(metrics.check("peak", &x, &y, &limit).is_err());
        metrics.check("equal", &x, &x, &limit).unwrap();
        assert_eq!(metrics.cases, 1);
    }

    #[test]
    #[ignore = "requires CUDA, NVRTC and cuBLASLt"]
    fn gpu_embedding_norm_mixer_and_logits() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let mut ops = TextOps::new(stream.clone())?;
        let table = stream.clone_htod(&[bf(1.), bf(2.), bf(3.), bf(4.)])?;
        let x = ops.embedding(&table, &[1, 0, 1], 2)?;
        assert_eq!(
            stream.clone_dtoh(&x)?,
            [bf(3.), bf(4.), bf(1.), bf(2.), bf(3.), bf(4.)]
        );
        let x4 = ops.embedding(&table, &[1, 1, 1, 1], 2)?;
        assert_eq!(stream.clone_dtoh(&x4)?, [bf(3.), bf(4.)].repeat(4));
        let logits = ops.lm_head(&x, &table, 2)?;
        assert_eq!(
            stream.clone_dtoh(&logits)?,
            [11., 25., 5., 11., 11., 25.].map(bf)
        );
        let x = stream.clone_htod(&[[bf(2.); 128], [bf(-4.); 128]].concat())?;
        let w = stream.clone_htod(&[bf(0.5); 256])?;
        let y = ops.rms_norm(&x, &w, 128, 1e-6, None)?;
        assert_eq!(
            stream.clone_dtoh(&y)?,
            [[bf(1.5); 128], [bf(-1.5); 128]].concat()
        );
        let gate = stream.alloc_zeros::<u16>(256)?;
        let gw = stream.clone_htod(&[bf(2.); 128])?;
        let gated = ops.rms_norm(&x, &gw, 128, 1e-6, Some(&gate))?;
        assert_eq!(
            stream.clone_dtoh(&gated)?,
            [[bf(1.); 128], [bf(-1.); 128]].concat()
        );
        assert!(ops.rms_norm(&x, &gw, 128, 1e-6, Some(&gw)).is_err());
        let zeros = stream.alloc_zeros::<u16>(256 * 16)?;
        let mix = ops.final_mixer(&x, &zeros, &zeros, 128, 2)?;
        assert_eq!(stream.clone_dtoh(&mix)?, vec![bf(-0.5); 128]);
        // `final_mixer_rows` is close to `final_mixer`.
        {
            let x_m: Vec<u16> = (0..8192)
                .map(|i| bf(((i * 7 % 29) as f32 - 14.0) * 0.0625))
                .collect();
            let d_m: Vec<u16> = (0..256 * 8192)
                .map(|i| bf(((i * 3 % 19) as f32 - 9.0) * 0.03125))
                .collect();
            let u_m: Vec<u16> = (0..8192 * 256)
                .map(|i| bf(((i * 5 % 23) as f32 - 11.0) * 0.03125))
                .collect();
            let dx_m = stream.clone_htod(&x_m)?;
            let dd_m = stream.clone_htod(&d_m)?;
            let du_m = stream.clone_htod(&u_m)?;
            let got_m1 = ops.final_mixer_rows(&dx_m, &dd_m, &du_m)?;
            let want_m1 = ops.final_mixer(&dx_m, &dd_m, &du_m, 2048, 4)?;
            let d_mix = diff_bf16(&stream.clone_dtoh(&got_m1)?, &stream.clone_dtoh(&want_m1)?)?;
            assert!(d_mix.rel_l2 < 2e-3, "final_mixer_rows diff={d_mix:?}");
        }
        for (name, f) in [
            ("vocab_max_part_bf16", &ops.vocab_max_part),
            ("vocab_max_final", &ops.vocab_max_final),
            ("vocab_filter_min_p_bf16", &ops.vocab_filter),
        ] {
            assert_eq!(
                f.get_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
                )?,
                0,
                "{name} spilled to local memory"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_sample_row_matches_cpu_across_modes_and_edges() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let ops = TextOps::new(stream.clone())?;
        let vocab = 248_320usize;

        // 1. Greedy ties including -0.0 vs +0.0.
        let mut neg_zero = vec![bf(-1.0); vocab];
        neg_zero[1234] = 0x8000u16; // -0.0
        neg_zero[5678] = 0x0000u16; // +0.0
        let dev = stream.clone_htod(&neg_zero)?;
        assert_eq!(
            ops.sample_row(dev.slice(..), &Sampling::GREEDY, &mut Random::new(0))?,
            1234
        );

        // 2. Non-finite rejection (NaN and Inf).
        for bad_bits in [0x7FC0u16, 0x7F80u16, 0xFF80u16] {
            let mut bad = vec![bf(1.0); vocab];
            bad[200_000] = bad_bits;
            let dev = stream.clone_htod(&bad)?;
            assert!(
                ops.sample_row(dev.slice(..), &Sampling::GREEDY, &mut Random::new(0))
                    .is_err()
            );
            assert!(
                ops.sample_row(dev.slice(..), &Sampling::default(), &mut Random::new(0))
                    .is_err()
            );
        }

        // 3. Default sampling and temperature clamping across 50 seeds.
        let mut peaked = vec![bf(-20.0); vocab];
        for (idx, val) in [
            (10usize, 10.0f32),
            (42, 9.5),
            (7, 9.5),
            (100_000, 8.25),
            (248_319, 7.125),
            (500, 6.0),
        ] {
            peaked[idx] = bf(val);
        }
        let cpu_peaked: Vec<f32> = peaked
            .iter()
            .map(|&b| rllm_checkpoint::fp8::bf16_to_f32(b))
            .collect();
        let dev_peaked = stream.clone_htod(&peaked)?;
        for s in [
            Sampling::default(),
            Sampling {
                temperature: 1e-39,
                ..Sampling::default()
            },
            Sampling {
                min_p: 1.0,
                ..Sampling::default()
            },
        ] {
            for seed in 0..25 {
                let g = ops.sample_row(dev_peaked.slice(..), &s, &mut Random::new(seed))?;
                let c = s.draw(&cpu_peaked, &mut Random::new(seed)).unwrap();
                assert_eq!(g, c, "mismatch for {s:?} seed={seed}");
            }
        }

        // 4. Fallback when more than 256 tokens pass min_p.
        let mut flat = vec![bf(-10.0); vocab];
        for (i, slot) in flat.iter_mut().take(600).enumerate() {
            *slot = bf(5.0 - (i as f32) * 0.002);
        }
        let cpu_flat: Vec<f32> = flat
            .iter()
            .map(|&b| rllm_checkpoint::fp8::bf16_to_f32(b))
            .collect();
        let dev_flat = stream.clone_htod(&flat)?;
        let s = Sampling::default();
        for seed in 0..10 {
            let g = ops.sample_row(dev_flat.slice(..), &s, &mut Random::new(seed))?;
            let c = s.draw(&cpu_flat, &mut Random::new(seed)).unwrap();
            assert_eq!(g, c, "fallback mismatch seed={seed}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_qwen_rms_warp32_matches_qwen_rms_bit_exact() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let ops = TextOps::new(stream.clone())?;
        assert_eq!(
            ops.rms_warp32.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "qwen_rms_warp32 spilled to local memory"
        );

        // Ungated (group = 2048/128) and gated (group = 128/2048) past 16 groups.
        for (rows_n, width, group, gated) in [
            (32usize, 8192usize, 2048usize, false),
            (25usize, 128usize, 128usize, false),
            (25usize, 128usize, 128usize, true),
            (20usize, 2048usize, 2048usize, true),
        ] {
            let x_h: Vec<u16> = (0..rows_n * width)
                .map(|i| bf(((i * 7 % 29) as f32 - 14.0) * 0.125))
                .collect();
            let w_h: Vec<u16> = (0..width)
                .map(|i| bf(((i * 5 % 23) as f32 - 11.0) * 0.05))
                .collect();
            let g_h: Vec<u16> = (0..rows_n * width)
                .map(|i| bf(((i * 3 % 19) as f32 - 9.0) * 0.15))
                .collect();
            let d_x = stream.clone_htod(&x_h)?;
            let d_w = stream.clone_htod(&w_h)?;
            let d_g = stream.clone_htod(&g_h)?;

            let got = ops.rms_norm(
                &d_x,
                &d_w,
                group,
                1e-6,
                if gated { Some(&d_g) } else { None },
            )?;
            let total_groups = (rows_n * width / group) as u32;
            let width_u32 = width as u32;
            let group_u32 = group as u32;
            let eps = 1e-6f32;
            let gated_i = i32::from(gated);
            let mut ref_out = stream.alloc_zeros::<u16>(rows_n * width)?;
            let mut launch = stream.launch_builder(&ops.rms);
            launch
                .arg(&d_x)
                .arg(&d_w)
                .arg(if gated { &d_g } else { &d_x })
                .arg(&mut ref_out)
                .arg(&width_u32)
                .arg(&group_u32)
                .arg(&eps)
                .arg(&gated_i);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (total_groups, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            assert_eq!(
                stream.clone_dtoh(&got)?,
                stream.clone_dtoh(&ref_out)?,
                "rms_warp32 mismatch width={width} group={group} gated={gated}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_rows_of_a_step_match_single_rows() -> Result<()> {
        use crate::step::{
            Regime,
            testing::{noise, upload},
        };
        let ctx = CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let mut ops = TextOps::new(s.clone())?;
        let regime = Regime::of([0], 2048, true);
        let row = |x: &Buffer, width: usize, i: usize| -> Result<Buffer> {
            let mut one = s.alloc_zeros::<u16>(width)?;
            s.memcpy_dtod(&x.slice(i * width..(i + 1) * width), &mut one)?;
            Ok(one)
        };

        let table = noise(&s, 10 * 2048, 1)?;
        let ids = [7u32, 0, 9, 7, 3];
        let input = upload(&s, |d| d.id[..5].copy_from_slice(&ids))?;
        let got = ops.embedding_rows(&table, &Step::new(&input, 5, regime), 2048)?;
        let got = s.clone_dtoh(&*got)?;
        let host = s.clone_dtoh(&table)?;
        for (i, four) in got.as_chunks::<8192>().0.iter().enumerate() {
            let want = &host[ids[i] as usize * 2048..][..2048];
            assert!(four.chunks(2048).all(|one| one == want));
        }

        let (w, down) = (noise(&s, 8192, 2)?, noise(&s, 256 * 8192, 3)?);
        let up = noise(&s, 256 * 8192, 4)?;
        for m in [1, 2, 3, 16] {
            let x = noise(&s, m * 8192, 5)?;
            let mut norm = s.alloc_zeros::<u16>(m * 8192)?;
            ops.rms_norm_rows(&s, &x, &w, &mut norm, 2048, 1e-6, m)?;
            let mixed = ops.final_mixer_rows(&norm, &down, &up)?;
            let (norm, mixed) = (s.clone_dtoh(&norm)?, s.clone_dtoh(&*mixed)?);
            for i in 0..m {
                let one = ops.rms_norm(&row(&x, 8192, i)?, &w, 2048, 1e-6, None)?;
                let mix = ops.final_mixer_rows(&one, &down, &up)?;
                assert!(norm[i * 8192..][..8192] == s.clone_dtoh(&*one)?);
                assert!(mixed[i * 2048..][..2048] == s.clone_dtoh(&*mix)?);
            }
        }

        // Rows with different sampling: default, greedy, many that pass, a broken one, no min-p.
        const N: usize = 248_320;
        let mut logits = s.clone_dtoh(&noise(&s, 5 * N, 6)?)?;
        logits[10] = bf(9.);
        logits[500] = bf(8.5);
        logits[N + 77] = bf(3.);
        logits[3 * N + 200_000] = 0x7fc0;
        let logits = s.clone_htod(&logits)?;
        let min_p = [0.05f32, 0.05, 0.3, 0.05, 0.];
        let input = upload(&s, |d| {
            for (i, p) in min_p.into_iter().enumerate() {
                d.min_p[i] = u32::from(i != 1 && p > 0.);
                d.temperature[i] = 0.7;
                d.ln_min_p[i] = p.ln();
            }
        })?;
        let mut out = s.alloc_zeros::<u32>(5 * SAMPLE_WORDS)?;
        let step = Step::new(&input, 5, regime);
        ops.sample_rows(logits.slice(..), &step, &mut out)?;
        let out = s.clone_dtoh(&out)?;
        for (i, words) in out.chunks(SAMPLE_WORDS).enumerate() {
            let host: Vec<f32> = s
                .clone_dtoh(&logits.slice(i * N..(i + 1) * N))?
                .iter()
                .map(|&v| rllm_checkpoint::fp8::bf16_to_f32(v))
                .collect();
            assert_eq!(words[2], u32::from(i == 3));
            if i == 3 {
                continue;
            }
            let best = host.iter().copied().fold(f32::MIN, f32::max);
            let first = host.iter().position(|&v| v == best).unwrap();
            assert_eq!((f32::from_bits(words[0]), words[1]), (best, first as u32));
            let limit = best / 0.7 + min_p[i].ln();
            let pass = match i {
                1 | 4 => 0,
                _ => host.iter().filter(|&&v| v / 0.7 >= limit).count(),
            };
            assert_eq!(words[3] as usize, pass, "row {i}");
            if pass <= SAMPLE_KEPT {
                let mut kept: Vec<_> = (0..pass)
                    .map(|k| (words[4 + k] as usize, words[4 + SAMPLE_KEPT + k]))
                    .collect();
                kept.sort_unstable();
                let want: Vec<_> = (0..N)
                    .filter(|&v| pass > 0 && host[v] / 0.7 >= limit)
                    .map(|v| (v, (host[v] / 0.7).to_bits()))
                    .collect();
                assert_eq!(kept, want);
            }
        }
        assert!(out[3] == 2 && out[2 * SAMPLE_WORDS + 3] as usize > SAMPLE_KEPT);
        Ok(())
    }
}
