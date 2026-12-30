//! Qwen4 PLE injection from the concatenated BF16 n-gram rows.
use crate::workspace::{self, Scratch};
use crate::{
    Result, RuntimeError,
    first_token::{Metrics, TextOps, dim, room_for, rows},
    gemm::{Bf16Gemm, Reduction},
    kernels::RUNTIME_CUDA_SRC,
    replay::{RunReport, ToleranceFile},
    replay_images::ReplayOptions,
    step::{PLE_STATE, Step},
    summary::Summary,
    weights::{Weight, Weights},
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig,
    PushKernelArg,
};
use rllm_checkpoint::{
    manifest::{Identity, Manifest},
    ngram::NgramHistory,
    safetensors::SavedTensors,
};
use rllm_cuda::{GpuDeviceInfo, compile_cuda_source};
use std::{fs, path::Path, sync::Arc};

const H: usize = 2048;
const WIDTH: usize = 4 * H;
const HISTORY: usize = 9;
type Buf = CudaSlice<u16>;

pub struct PleCache {
    pub(crate) history: Scratch<u16>,
}

pub struct PleOps {
    stream: Arc<CudaStream>,
    gate_fn: CudaFunction,
    conv_fn: CudaFunction,
    conv_rows_fn: CudaFunction,
    window: Option<PleWindowOps>,
    conv_parallel_fn: CudaFunction,
    conv_save_fn: CudaFunction,
    scale_fn: CudaFunction,
    gemm: Bf16Gemm,
    text: TextOps,
    eps: f32,
    key: Weight<u16>,
    value: Weight<u16>,
    norm_key: Weight<u16>,
    norm_query: Weight<u16>,
    norm_conv: Weight<u16>,
    conv: Weight<u16>,
}

fn module(stream: &Arc<CudaStream>) -> Result<Arc<CudaModule>> {
    let ctx = stream.context();
    let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
    let src = format!("{}\n{}", RUNTIME_CUDA_SRC, include_str!("ple.cu"));
    Ok(ctx.load_module(compile_cuda_source(&src, info.compute_capability)?)?)
}

#[derive(Clone)]
struct PleWindowOps {
    conv_window_rows: CudaFunction,
    conv_commit_rows: CudaFunction,
}

impl PleWindowOps {
    fn new(module: &Arc<CudaModule>) -> Result<Self> {
        Ok(Self {
            conv_window_rows: module.load_function("ple_conv_window_rows")?,
            conv_commit_rows: module.load_function("ple_conv_commit_rows")?,
        })
    }
}

fn window_module(stream: &Arc<CudaStream>) -> Result<Arc<CudaModule>> {
    let ctx = stream.context();
    let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
    let src = format!(
        "{}\n{}\n{}",
        RUNTIME_CUDA_SRC,
        include_str!("ple.cu"),
        include_str!("ple_window.cu")
    );
    Ok(ctx.load_module(compile_cuda_source(&src, info.compute_capability)?)?)
}

impl PleOps {
    pub fn load(pool: &Weights) -> Result<Self> {
        let manifest = &pool.loaded().manifest;
        let stream = pool.stream().clone();
        let t = &manifest.config.text_config;
        if t.ple_layer_ids != [2]
            || t.hidden_size != H as u64
            || t.ple_embed_dim != H as u64
            || t.hc_count != 4
            || t.ple_conv_kernel_size != 4
            || t.ngram_size != 3
        {
            return Err(RuntimeError::Invalid("unsupported PLE dimensions".into()));
        }
        let weight = |key: &str, len: usize| -> Result<Weight<u16>> {
            let name = format!("model.language_model.layers.1.ple.{key}.weight");
            let raw = pool.bf16(&name)?;
            if raw.len() != len {
                return Err(RuntimeError::Invalid(format!("invalid BF16 tensor {name}")));
            }
            Ok(raw)
        };
        let module = module(&stream)?;
        Ok(Self {
            eps: t
                .rms_norm_eps
                .ok_or_else(|| RuntimeError::Invalid("missing epsilon".into()))?,
            key: weight("key_proj", WIDTH * H)?,
            value: weight("value_proj", H * H)?,
            norm_key: weight("norm_key", WIDTH)?,
            norm_query: weight("norm_query", WIDTH)?,
            norm_conv: weight("norm_conv", WIDTH)?,
            conv: weight("conv1d", WIDTH * 4)?,
            gate_fn: module.load_function("ple_gate")?,
            conv_fn: module.load_function("ple_conv")?,
            conv_rows_fn: module.load_function("ple_conv_rows")?,
            window: None,
            conv_parallel_fn: module.load_function("ple_conv_parallel")?,
            conv_save_fn: module.load_function("ple_conv_save_history")?,
            scale_fn: module.load_function("ple_fp8_scale_to_bf16")?,
            text: TextOps::new(stream.clone())?,
            gemm: Bf16Gemm::new(stream.clone())?,
            stream,
        })
    }

    /// Whether the window kernels are compiled.
    #[cfg(test)]
    pub(crate) fn window_compiled(&self) -> bool {
        self.window.is_some()
    }

    fn window_ops(&mut self) -> Result<PleWindowOps> {
        if self.window.is_none() {
            let module = window_module(&self.stream)?;
            self.window = Some(PleWindowOps::new(&module)?);
        }
        Ok(self
            .window
            .as_ref()
            .expect("PLE window module initialized")
            .clone())
    }

    pub fn cache(&self) -> Result<PleCache> {
        Ok(PleCache {
            history: workspace::state(&self.stream, WIDTH * HISTORY)?,
        })
    }

    /// Decode raw FP8 E4M3 PLE rows and multiply by the global BF16 scale on GPU.
    pub fn scale_raw(
        &self,
        raw_fp8: &CudaSlice<u8>,
        weight_scale_bf16: u16,
    ) -> Result<Scratch<u16>> {
        self.scale_raw_view(raw_fp8.slice(..), weight_scale_bf16)
    }

    pub(crate) fn scale_raw_view(
        &self,
        raw_fp8: CudaView<'_, u8>,
        weight_scale_bf16: u16,
    ) -> Result<Scratch<u16>> {
        rows(raw_fp8.len(), H)?;
        let elems = dim(raw_fp8.len())?;
        let count = raw_fp8.len() as u64;
        let mut out = workspace::uninit::<u16>(&self.stream, raw_fp8.len())?;
        let mut call = self.stream.launch_builder(&self.scale_fn);
        call.arg(&raw_fp8)
            .arg(out.write())
            .arg(&weight_scale_bf16)
            .arg(&count);
        // SAFETY: `raw_fp8` and `out` hold `count` elements, and `weight_scale_bf16` is BF16.
        unsafe {
            call.launch(LaunchConfig::for_num_elems(elems))?;
        }
        Ok(out)
    }

    /// Return the additive branch only, before the attention hyper-connection.
    pub fn forward(
        &mut self,
        embeddings: &Buf,
        hidden: &Buf,
        cache: &mut PleCache,
    ) -> Result<Scratch<u16>> {
        self.forward_with_aux(embeddings, hidden, cache, None)
    }

    pub(crate) fn forward_with_aux(
        &mut self,
        embeddings: &Buf,
        hidden: &Buf,
        cache: &mut PleCache,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<Scratch<u16>> {
        let n = rows(embeddings.len(), H)?;
        if rows(hidden.len(), WIDTH)? != n {
            return Err(RuntimeError::Invalid("PLE sequence lengths differ".into()));
        }
        let groups = dim(n * 4)?;
        let mut key = workspace::uninit(&self.stream, n * WIDTH)?;
        let mut value = workspace::uninit(&self.stream, n * H)?;
        let mut query = workspace::uninit(&self.stream, n * WIDTH)?;
        let mut query_done_on_aux = false;
        if let Some(aux) = aux {
            aux.fork(&self.stream)?;
            if n == 1 {
                aux.bf
                    .matmul_m1_fast(embeddings, &self.value, value.write(), H, H)?;
            } else {
                aux.bf.matmul_with_reduction(
                    embeddings,
                    &self.value,
                    value.write(),
                    n,
                    H,
                    H,
                    Reduction::LibraryDefault,
                )?;
            }
            self.text.rms_norm_into_on(
                &aux.stream,
                hidden,
                &self.norm_query,
                query.write(),
                H,
                self.eps,
                None,
            )?;
            query_done_on_aux = true;
            if n == 1 {
                self.gemm
                    .matmul_m1_fast(embeddings, &self.key, key.write(), WIDTH, H)?;
            } else {
                self.gemm.matmul_with_reduction(
                    embeddings,
                    &self.key,
                    key.write(),
                    n,
                    WIDTH,
                    H,
                    Reduction::LibraryDefault,
                )?;
            }
            aux.join(&self.stream)?;
        } else {
            self.gemm.matmul_with_reduction(
                embeddings,
                &self.key,
                key.write(),
                n,
                WIDTH,
                H,
                Reduction::LibraryDefault,
            )?;
            self.gemm.matmul_with_reduction(
                embeddings,
                &self.value,
                value.write(),
                n,
                H,
                H,
                Reduction::LibraryDefault,
            )?;
        }
        let key = self
            .text
            .rms_norm(&key, &self.norm_key, H, self.eps, None)?;
        if !query_done_on_aux {
            self.text.rms_norm_into_on(
                &self.stream,
                hidden,
                &self.norm_query,
                query.write(),
                H,
                self.eps,
                None,
            )?;
        }
        let mut gated = self.gate(&key, &query, &value, groups)?;
        let x = self
            .text
            .rms_norm(&gated, &self.norm_conv, H, self.eps, None)?;
        convolve(
            &self.stream,
            &self.conv_fn,
            &self.conv_parallel_fn,
            &self.conv_save_fn,
            &x,
            &self.conv,
            cache,
            gated.write(),
        )?;
        Ok(gated)
    }

    fn gate(&self, key: &Buf, query: &Buf, value: &Buf, groups: u32) -> Result<Scratch<u16>> {
        let mut gated = workspace::uninit::<u16>(&self.stream, key.len())?;
        let mut call = self.stream.launch_builder(&self.gate_fn);
        call.arg(key).arg(query).arg(value).arg(&mut gated);
        // SAFETY: each block owns H elements and reads the value row shared by four groups.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (groups, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(gated)
    }

    /// The additive branch for the rows of a decode step.
    pub(crate) fn forward_rows(
        &mut self,
        embeddings: &Buf,
        hidden: &Buf,
        step: &Step<'_>,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<Scratch<u16>> {
        self.forward_rows_inner(embeddings, hidden, step, aux, false)
            .map(|(gated, _)| gated)
    }

    /// Run the PLE rows while retaining normalized convolution input for commit.
    pub(crate) fn forward_window_rows(
        &mut self,
        embeddings: &Buf,
        hidden: &Buf,
        step: &Step<'_>,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<(Scratch<u16>, Scratch<u16>)> {
        self.forward_rows_inner(embeddings, hidden, step, aux, true)
    }

    fn forward_rows_inner(
        &mut self,
        embeddings: &Buf,
        hidden: &Buf,
        step: &Step<'_>,
        aux: &mut crate::exec::AuxBranch,
        window: bool,
    ) -> Result<(Scratch<u16>, Scratch<u16>)> {
        let n = step.rows;
        if embeddings.len() != n * H || hidden.len() != n * WIDTH {
            return Err(RuntimeError::Invalid("PLE sequence lengths differ".into()));
        }
        let mut key = workspace::uninit(&self.stream, n * WIDTH)?;
        let mut value = workspace::uninit(&self.stream, n * H)?;
        let mut query = workspace::uninit(&self.stream, n * WIDTH)?;
        aux.fork(&self.stream)?;
        aux.bf
            .matmul_rows(embeddings, &self.value, value.write(), n, H, H)?;
        let (eps, norm) = (self.eps, &self.norm_query);
        self.text
            .rms_norm_rows(&aux.stream, hidden, norm, query.write(), H, eps, n)?;
        self.gemm
            .matmul_rows(embeddings, &self.key, key.write(), n, WIDTH, H)?;
        aux.join(&self.stream)?;
        let mut normed = workspace::uninit(&self.stream, n * WIDTH)?;
        let (stream, norm) = (&self.stream, &self.norm_key);
        self.text
            .rms_norm_rows(stream, &key, norm, normed.write(), H, eps, n)?;
        let mut gated = self.gate(&normed, &query, &value, dim(n * 4)?)?;
        let norm = &self.norm_conv;
        self.text
            .rms_norm_rows(stream, &gated, norm, normed.write(), H, eps, n)?;
        let (input, state) = (step.input(), step.state(PLE_STATE));
        if window {
            let ops = self.window_ops()?;
            let mut call = self.stream.launch_builder(&ops.conv_window_rows);
            call.arg(&normed)
                .arg(&*self.conv)
                .arg(&input)
                .arg(&state)
                .arg(&mut gated);
            // SAFETY: the window kernel receives WIDTH lanes per group and valid history pointers.
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (32, n as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
        } else {
            let mut call = self.stream.launch_builder(&self.conv_rows_fn);
            call.arg(&normed)
                .arg(&*self.conv)
                .arg(&input)
                .arg(&state)
                .arg(&mut gated);
            // SAFETY: WIDTH lanes per group, each with its own weights and history entries. The step
            // holds the address of the history of every group.
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (32, dim(n)?, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
        }
        Ok((gated, normed))
    }

    /// Commit the first accepted PLE rows into each group's history.
    pub(crate) fn conv_commit_rows(
        &mut self,
        x: &Buf,
        step: &Step<'_>,
        accepted: &CudaSlice<i32>,
    ) -> Result<()> {
        if x.len() < step.rows * WIDTH || accepted.len() < 16 {
            return Err(RuntimeError::Invalid("PLE commit shape mismatch".into()));
        }
        let state = step.state(PLE_STATE);
        let input = step.input();
        let ops = self.window_ops()?;
        let mut call = self.stream.launch_builder(&ops.conv_commit_rows);
        call.arg(x).arg(&input).arg(&state).arg(accepted);
        // SAFETY: the commit kernel receives WIDTH lanes per group and valid history pointers.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, step.rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn convolve(
    stream: &Arc<CudaStream>,
    conv_fn: &CudaFunction,
    conv_parallel_fn: &CudaFunction,
    conv_save_fn: &CudaFunction,
    x: &Buf,
    w: &Buf,
    cache: &mut PleCache,
    gated: &mut Buf,
) -> Result<()> {
    let n = dim(rows(x.len(), WIDTH)?)?;
    if gated.len() != x.len() || w.len() != WIDTH * 4 || cache.history.len() != WIDTH * HISTORY {
        return Err(RuntimeError::Invalid(
            "invalid PLE convolution buffers".into(),
        ));
    }
    if n == 1 {
        let mut call = stream.launch_builder(conv_fn);
        call.arg(x)
            .arg(w)
            .arg(&mut cache.history)
            .arg(gated)
            .arg(&n);
        // SAFETY: exactly WIDTH lanes, each with its own four weights and nine history entries.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
    } else {
        let mut call = stream.launch_builder(conv_parallel_fn);
        call.arg(x).arg(w).arg(&cache.history).arg(gated).arg(&n);
        // SAFETY: (8, cdiv(n, 32), 256) processes 4 channels per thread across tiled windows [t0, t0+32).
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (8, n.div_ceil(32), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let mut save_call = stream.launch_builder(conv_save_fn);
        save_call.arg(x).arg(&mut cache.history).arg(&n);
        // SAFETY: (32, 1, 256) updates 9-entry history for each of WIDTH=8192 channels after conv reads it.
        unsafe {
            save_call.launch(LaunchConfig {
                grid_dim: (32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
    }
    Ok(())
}

pub fn replay_ple(dir: &Path, reference: &Path, gpu: usize, summary: &mut Summary) -> Result<()> {
    replay_ple_with(dir, reference, gpu, &ReplayOptions::default(), summary)
}

/// As [`replay_ple`], for what `options` ask for. The rows of the table that the tokens
/// `<|image_pad|>` take, by the n-grams they are in, are held to those of the reference too.
pub fn replay_ple_with(
    dir: &Path,
    reference: &Path,
    gpu: usize,
    options: &ReplayOptions<'_>,
    summary: &mut Summary,
) -> Result<()> {
    let (_, manifest) = Manifest::read(dir, Identity::default())?;
    let run: RunReport = serde_json::from_slice(&fs::read(reference.join("run.json"))?)?;
    let tol: ToleranceFile = serde_json::from_slice(&fs::read(reference.join("tolerance.json"))?)?;
    let limit = |key: &str| {
        tol.blocks
            .get(key)
            .and_then(|b| b.limit.as_ref())
            .ok_or_else(|| RuntimeError::Invalid(format!("missing {key} limit")))
    };
    // The text reference has eight prompts.
    let whole = options.card.is_some() || run.run.prompts.len() == 8;
    if !whole || run.run.layers != manifest.config.text_config.num_hidden_layers {
        return Err(RuntimeError::Invalid("incomplete PLE run".into()));
    }
    let prompts = options.prompts(run)?;
    let ctx = CudaContext::new(gpu)?;
    println!("GPU {}", GpuDeviceInfo::probe(&ctx, gpu)?.name);
    let stream = ctx.new_stream()?;
    let pool = Weights::window(dir, &manifest, &stream, 1..2)?;
    let workspace = crate::workspace::Workspace::new(&pool)?;
    let _guard = workspace.enter();
    let mut ops = PleOps::load(&pool)?;
    let mut out = Metrics::default();
    let mut state = Metrics::default();
    let eos = manifest.config.text_config.eos_token_id_or_default();
    for prompt in &prompts {
        let _room = room_for(prompt.ids.len());
        let mut cache = ops.cache()?;
        let mut history = NgramHistory::from_table(1, &manifest.ple_table, eos)?;
        for (step, n) in [("prefill", prompt.ids.len()), ("decode", 1)] {
            let path = reference.join(&prompt.name).join(step);
            let mut file = SavedTensors::open(&path.join("layer_01.safetensors"))?;
            let ids = SavedTensors::open(&path.join("inputs.safetensors"))?
                .read_i64("input_ids")?
                .1;
            let rows = history.step(0, &manifest.ple_table, &ids)?;
            let want = file.read_i64("layers.1.ple.ple_embedding.ngram_embedding.in.0")?;
            if !rows.iter().map(|&row| row as i64).eq(want.1) {
                return Err(RuntimeError::Verification(format!(
                    "{} {step} rows of the PLE table",
                    prompt.name
                )));
            }
            let emb = file.read_bf16("layers.1.ple.ple_embedding.out")?.1;
            let query = file.read_bf16("layers.1.ple.norm_query.in.0")?.1;
            if emb.len() != n * H {
                return Err(RuntimeError::Invalid("wrong PLE input length".into()));
            }
            let got = ops.forward(
                &stream.clone_htod(&emb)?,
                &stream.clone_htod(&query)?,
                &mut cache,
            )?;
            let label = format!("{} {step}", prompt.name);
            out.check(
                &format!("{label} ple.out"),
                &stream.clone_dtoh(&got)?,
                &file.read_bf16("layers.1.ple.out")?.1,
                limit("ple.out")?,
            )?;
            state.check(
                &format!("{label} ple.conv_state"),
                &stream.clone_dtoh(&cache.history)?,
                &file.read_bf16("cache.conv_states.1")?.1,
                limit("ple.conv_state")?,
            )?;
        }
    }
    ctx.check_err()?;
    out.report(summary, "ple.out");
    state.report(summary, "ple.conv_state");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;
    #[test]
    #[ignore = "requires CUDA"]
    fn short_ple_prefill_and_decode() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let module = module(&stream)?;
        let conv_fn = module.load_function("ple_conv")?;
        let conv_parallel_fn = module.load_function("ple_conv_parallel")?;
        let conv_save_fn = module.load_function("ple_conv_save_history")?;
        assert_eq!(
            conv_parallel_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "ple_conv_parallel spilled to local memory"
        );
        // Isolate the lag-3 tap so decode must read the prefill state.
        let weights = stream.clone_htod(&[0u16, 0, bf(1.), 0].repeat(WIDTH))?;
        for prefill in [1, 5] {
            let mut cache = PleCache {
                history: stream.alloc_zeros(WIDTH * HISTORY)?.into(),
            };
            let mut past = 0;
            for n in [prefill, 1] {
                let input: Vec<_> = (1..=n)
                    .flat_map(|i| std::iter::repeat_n(bf((past + i) as f32), WIDTH))
                    .collect();
                let mut y = stream.alloc_zeros(n * WIDTH)?;
                convolve(
                    &stream,
                    &conv_fn,
                    &conv_parallel_fn,
                    &conv_save_fn,
                    &stream.clone_htod(&input)?,
                    &weights,
                    &mut cache,
                    &mut y,
                )?;
                for (i, row) in stream
                    .clone_dtoh(&y)?
                    .as_chunks::<WIDTH>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let z = (past + i + 1).saturating_sub(3) as f32;
                    assert!(row.iter().all(|&v| v == bf(z / (1. + (-z).exp()))));
                }
                past += n;
                let expected: Vec<_> = (0..HISTORY)
                    .map(|i| bf((past + i + 1).saturating_sub(HISTORY) as f32))
                    .collect();
                assert_eq!(stream.clone_dtoh(&cache.history)?, expected.repeat(WIDTH));
            }
        }
        // Verify ple_conv_parallel + ple_conv_save_history matches serial ple_conv bit-for-bit across all 4 taps.
        let w_mix: Vec<u16> = (0..WIDTH * 4)
            .map(|i| bf(((i % 13) as f32 - 6.0) * 0.125))
            .collect();
        let w_mix_dev = stream.clone_htod(&w_mix)?;
        for n in [2usize, 5, 9, 32, 33, 70] {
            let init_hist: Vec<u16> = (0..WIDTH * HISTORY)
                .map(|i| bf(((i * 7 % 17) as f32 - 8.0) * 0.0625))
                .collect();
            let input: Vec<u16> = (0..n * WIDTH)
                .map(|i| bf(((i * 5 % 19) as f32 - 9.0) * 0.125))
                .collect();
            let init_gated: Vec<u16> = (0..n * WIDTH)
                .map(|i| bf(((i * 3 % 11) as f32 - 5.0) * 0.0625))
                .collect();
            let x_dev = stream.clone_htod(&input)?;
            let mut y_ref = stream.clone_htod(&init_gated)?;
            let mut h_ref = stream.clone_htod(&init_hist)?;
            let n_u32 = n as u32;
            let mut ref_call = stream.launch_builder(&conv_fn);
            ref_call
                .arg(&x_dev)
                .arg(&w_mix_dev)
                .arg(&mut h_ref)
                .arg(&mut y_ref)
                .arg(&n_u32);
            // SAFETY: test buffers match `n * WIDTH` and `WIDTH * HISTORY`.
            unsafe {
                ref_call.launch(LaunchConfig {
                    grid_dim: (32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            let mut cache = PleCache {
                history: stream.clone_htod(&init_hist)?.into(),
            };
            let mut y_par = stream.clone_htod(&init_gated)?;
            convolve(
                &stream,
                &conv_fn,
                &conv_parallel_fn,
                &conv_save_fn,
                &x_dev,
                &w_mix_dev,
                &mut cache,
                &mut y_par,
            )?;
            assert_eq!(stream.clone_dtoh(&y_par)?, stream.clone_dtoh(&y_ref)?);
            assert_eq!(
                stream.clone_dtoh(&cache.history)?,
                stream.clone_dtoh(&h_ref)?
            );
        }
        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn ple_fp8_scale_matches_cpu_for_all_bytes() -> Result<()> {
        use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne, fp8_e4m3_to_f32};
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let module = module(&stream)?;
        let scale_fn = module.load_function("ple_fp8_scale_to_bf16")?;
        let raw: Vec<u8> = (0..H).map(|i| i as u8).collect();
        let scale_bf16 = bf(0.375);
        let scale_f32 = bf16_to_f32(scale_bf16);
        let raw_dev = stream.clone_htod(&raw)?;
        let mut out_dev = stream.alloc_zeros::<u16>(H)?;
        let count = H as u64;
        let mut call = stream.launch_builder(&scale_fn);
        call.arg(&raw_dev)
            .arg(&mut out_dev)
            .arg(&scale_bf16)
            .arg(&count);
        // SAFETY: `raw_dev` and `out_dev` hold `H` elements.
        unsafe {
            call.launch(LaunchConfig::for_num_elems(H as u32))?;
        }
        let got = stream.clone_dtoh(&out_dev)?;
        let want: Vec<u16> = raw
            .iter()
            .map(|&b| f32_to_bf16_rne(fp8_e4m3_to_f32(b) * scale_f32))
            .collect();
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let b = raw[i];
            if (b & 0x7f) == 0x7f {
                assert_ne!(g & 0x7fff, 0, "NaN byte {b}");
            } else {
                assert_eq!(g, w, "mismatch at byte {b:#04x}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_rows_of_a_step_match_single_rows() -> Result<()> {
        use crate::{
            exec::AuxBranch,
            step::{
                Regime,
                testing::{noise, upload},
            },
        };
        use cudarc::driver::DevicePtr;
        let ctx = CudaContext::new(0)?;
        // SAFETY: the two streams are synchronized by explicit events.
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let module = module(&s)?;
        let mut ops = PleOps {
            eps: 1e-6,
            key: noise(&s, WIDTH * H, 1)?.into(),
            value: noise(&s, H * H, 2)?.into(),
            norm_key: noise(&s, WIDTH, 3)?.into(),
            norm_query: noise(&s, WIDTH, 4)?.into(),
            norm_conv: noise(&s, WIDTH, 5)?.into(),
            conv: noise(&s, WIDTH * 4, 6)?.into(),
            gate_fn: module.load_function("ple_gate")?,
            conv_fn: module.load_function("ple_conv")?,
            conv_rows_fn: module.load_function("ple_conv_rows")?,
            window: None,
            conv_parallel_fn: module.load_function("ple_conv_parallel")?,
            conv_save_fn: module.load_function("ple_conv_save_history")?,
            scale_fn: module.load_function("ple_fp8_scale_to_bf16")?,
            text: TextOps::new(s.clone())?,
            gemm: Bf16Gemm::new(s.clone())?,
            stream: s.clone(),
        };
        let mut aux = AuxBranch::new(&ctx)?;
        let regime = Regime::of([0], 2048, true);
        let counts = [1usize, 4, 2, 3];
        let rows: usize = counts.iter().sum();
        let (e, x) = (noise(&s, rows * H, 7)?, noise(&s, rows * WIDTH, 8)?);
        let mut histories = Vec::new();
        for g in 0..counts.len() {
            histories.push(noise(&s, WIDTH * HISTORY, 20 + g as u64)?);
        }
        let mut alone = Vec::new();
        let mut first = 0;
        for (history, n) in histories.iter().zip(counts) {
            let mut own = s.alloc_zeros::<u16>(WIDTH * HISTORY)?;
            s.memcpy_dtod(history, &mut own)?;
            let mut out = Vec::new();
            for row in first..first + n {
                let mut e1 = s.alloc_zeros::<u16>(H)?;
                s.memcpy_dtod(&e.slice(row * H..(row + 1) * H), &mut e1)?;
                let mut x1 = s.alloc_zeros::<u16>(WIDTH)?;
                s.memcpy_dtod(&x.slice(row * WIDTH..(row + 1) * WIDTH), &mut x1)?;
                let at = own.device_ptr(&s).0;
                let input = upload(&s, |d| {
                    d.group(0, 0, 1);
                    d.state(PLE_STATE, 0, &[at]);
                })?;
                let y = ops.forward_rows(&e1, &x1, &Step::new(&input, 1, regime), &mut aux)?;
                out.extend(s.clone_dtoh(&*y)?);
            }
            alone.push((out, s.clone_dtoh(&own)?));
            first += n;
        }
        let input = upload(&s, |d| {
            let mut first = 0;
            for (g, n) in counts.into_iter().enumerate() {
                d.group(g, first, n);
                d.state(PLE_STATE, g, &[histories[g].device_ptr(&s).0]);
                first += n;
            }
        })?;
        let step = Step::new(&input, rows, regime);
        let (window_y, normed) = ops.forward_window_rows(&e, &x, &step, &mut aux)?;
        assert_eq!(window_y.len(), rows * WIDTH);
        assert_eq!(normed.len(), rows * WIDTH);
        let window_y = s.clone_dtoh(&*window_y)?;
        let y = ops.forward_rows(&e, &x, &step, &mut aux)?;
        let y = s.clone_dtoh(&*y)?;
        assert_eq!(window_y, y);
        assert!(y.iter().any(|v| v & 0x7fff != 0) && y.iter().all(|v| v & 0x7f80 != 0x7f80));
        let mut first = 0;
        for (g, (out, own)) in alone.iter().enumerate() {
            assert!(y[first..first + out.len()] == *out, "output of group {g}");
            assert!(s.clone_dtoh(&histories[g])? == *own, "history of group {g}");
            first += out.len();
        }
        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_ple_window_commit_rows() -> Result<()> {
        use crate::step::{
            Regime,
            testing::{noise, upload},
        };
        use cudarc::driver::DevicePtr;
        let ctx = CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let module = module(&s)?;
        let window_module = window_module(&s)?;
        let plain_fn = module.load_function("ple_conv_rows")?;
        let window_fn = window_module.load_function("ple_conv_window_rows")?;
        let commit_fn = window_module.load_function("ple_conv_commit_rows")?;
        let counts = [1usize, 4, 2, 3];
        let rows: usize = counts.iter().sum();
        let x = noise(&s, rows * WIDTH, 31)?;
        let w = noise(&s, WIDTH * 4, 32)?;
        let init = noise(&s, WIDTH * HISTORY, 34)?;
        let plain_hist: Vec<_> = (0..counts.len())
            .map(|_| s.clone_htod(&s.clone_dtoh(&init)?))
            .collect::<std::result::Result<_, _>>()?;
        let win_hist: Vec<_> = (0..counts.len())
            .map(|_| s.clone_htod(&s.clone_dtoh(&init)?))
            .collect::<std::result::Result<_, _>>()?;
        let plain_ptrs: Vec<_> = plain_hist.iter().map(|h| h.device_ptr(&s).0).collect();
        let win_ptrs: Vec<_> = win_hist.iter().map(|h| h.device_ptr(&s).0).collect();
        let input = upload(&s, |d| {
            let mut first = 0;
            for (g, &n) in counts.iter().enumerate() {
                d.group(g, first, n);
                d.state(PLE_STATE, g, &[plain_ptrs[g]]);
                first += n;
            }
        })?;
        let step = Step::new(&input, rows, Regime::of([0], 2048, true));
        let mut plain_out = s.alloc_zeros::<u16>(rows * WIDTH)?;
        let view = step.input();
        let state = step.state(PLE_STATE);
        let mut call = s.launch_builder(&plain_fn);
        call.arg(&x)
            .arg(&w)
            .arg(&view)
            .arg(&state)
            .arg(&mut plain_out);
        // SAFETY: the test launch uses the documented grid and contiguous buffers.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let input_win = upload(&s, |d| {
            let mut first = 0;
            for (g, &n) in counts.iter().enumerate() {
                d.group(g, first, n);
                d.state(PLE_STATE, g, &[win_ptrs[g]]);
                first += n;
            }
        })?;
        let win_step = Step::new(&input_win, rows, Regime::of([0], 2048, true));
        let before: Vec<_> = win_hist
            .iter()
            .map(|h| s.clone_dtoh(h))
            .collect::<std::result::Result<_, _>>()?;
        let mut win_out = s.alloc_zeros::<u16>(rows * WIDTH)?;
        let win_view = win_step.input();
        let win_state = win_step.state(PLE_STATE);
        let mut call = s.launch_builder(&window_fn);
        call.arg(&x)
            .arg(&w)
            .arg(&win_view)
            .arg(&win_state)
            .arg(&mut win_out);
        // SAFETY: the test launch uses the documented grid and contiguous buffers.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        assert_eq!(s.clone_dtoh(&win_out)?, s.clone_dtoh(&plain_out)?);
        for (h, old) in win_hist.iter().zip(before) {
            assert_eq!(s.clone_dtoh(h)?, old);
        }
        let accepted = s.clone_htod(&[1i32, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])?;
        let win_view = win_step.input();
        let win_state = win_step.state(PLE_STATE);
        let mut call = s.launch_builder(&commit_fn);
        call.arg(&x).arg(&win_view).arg(&win_state).arg(&accepted);
        // SAFETY: the test launch uses the documented grid and contiguous buffers.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let accepted_counts = [1usize, 3, 1, 2];
        let control_hist: Vec<_> = (0..counts.len())
            .map(|_| s.clone_htod(&s.clone_dtoh(&init)?))
            .collect::<std::result::Result<_, _>>()?;
        let control_ptrs: Vec<_> = control_hist.iter().map(|h| h.device_ptr(&s).0).collect();
        let control_input = upload(&s, |d| {
            let mut first = 0;
            for (g, (&n, &k)) in counts.iter().zip(&accepted_counts).enumerate() {
                d.group(g, first, k);
                d.state(PLE_STATE, g, &[control_ptrs[g]]);
                first += n;
            }
        })?;
        let control_step = Step::new(&control_input, rows, Regime::of([0], 2048, true));
        let mut control_out = s.alloc_zeros::<u16>(rows * WIDTH)?;
        let control_view = control_step.input();
        let control_state = control_step.state(PLE_STATE);
        let mut control_call = s.launch_builder(&plain_fn);
        control_call
            .arg(&x)
            .arg(&w)
            .arg(&control_view)
            .arg(&control_state)
            .arg(&mut control_out);
        // SAFETY: the control launch uses the same valid row layout as the plain kernel launch.
        unsafe {
            control_call.launch(LaunchConfig {
                grid_dim: (32, control_step.rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        for (got, want) in win_hist.iter().zip(control_hist) {
            assert_eq!(s.clone_dtoh(got)?, s.clone_dtoh(&want)?);
        }
        ctx.check_err()?;
        Ok(())
    }
}
