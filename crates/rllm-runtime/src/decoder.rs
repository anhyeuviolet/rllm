//! Qwen4 decoder subblocks. Attention and PLE can be supplied independently.
use crate::workspace::{self, Scratch};
use crate::{
    Result, RuntimeError,
    first_token::{Metrics, TextOps, dim, exact, room_for, rows},
    gemm::{Bf16Gemm, Fp8BlockGemm, Reduction},
    kernels::runtime_ptx,
    replay::{RunReport, ToleranceFile, diff_bf16},
    replay_images::ReplayOptions,
    weights::{Weight, Weights},
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use rllm_checkpoint::{
    fp8::bf16_to_f32,
    manifest::{Identity, Manifest},
    qwen4::{LayerType, TextConfig},
    safetensors::{Dtype, SavedTensors},
};
use rllm_cuda::GpuDeviceInfo;
use std::{fs, path::Path, sync::Arc};
#[cfg(test)]
use {crate::kernels::RUNTIME_CUDA_SRC, rllm_cuda::compile_cuda_source};

pub(crate) mod mtp_replay;

type Buffer = CudaSlice<u16>;

// The tables contain addresses only. The pool owns all FP8 and F32 data.
struct Projection {
    weights: CudaSlice<u64>,
    scales: CudaSlice<u64>,
    /// Keeps the weights alive. Only tests do without it.
    _pool: Option<Weights>,
}
impl Projection {
    fn load(src: &Weights, root: &str, prefix: &str, name: &str) -> Result<Self> {
        let t = &src.loaded().manifest.config.text_config;
        let n = t.num_experts as usize;
        let elements = (t.hidden_size * t.moe_intermediate_size) as usize;
        let mut weights = Vec::with_capacity(n);
        let mut scales = Vec::with_capacity(n);
        for e in 0..n {
            let p = format!("{root}.{prefix}.experts.{e}.{name}");
            weights.push(src.expert_ptr(&format!("{p}.weight"), Dtype::F8E4M3, elements)?);
            scales.push(src.expert_ptr(
                &format!("{p}.weight_scale_inv"),
                Dtype::F32,
                elements / (128 * 128),
            )?);
        }
        Ok(Self {
            weights: src.stream().clone_htod(&weights)?,
            scales: src.stream().clone_htod(&scales)?,
            _pool: Some(src.clone()),
        })
    }
}

pub(crate) struct Experts {
    gate: Projection,
    up: Projection,
    down: Projection,
    shared_gate: Weight<u16>,
    shared_up: Weight<u16>,
    shared_down: Weight<u16>,
    shared_logit: Weight<u16>,
    hidden: usize,
    inter: usize,
    shared: usize,
}
impl Experts {
    pub(crate) fn load(src: &Weights, layer: usize) -> Result<Self> {
        Self::load_prefix(src, layer, "model.language_model")
    }
    pub(crate) fn load_prefix(src: &Weights, layer: usize, root: &str) -> Result<Self> {
        let t = &src.loaded().manifest.config.text_config;
        let prefix = format!("layers.{layer}.mlp");
        let projection = |p| Projection::load(src, root, &prefix, p);
        let shared = |p: &str| src.bf_prefix(root, &format!("{prefix}.shared_expert.{p}"));
        Ok(Self {
            gate: projection("gate_proj")?,
            up: projection("up_proj")?,
            down: projection("down_proj")?,
            shared_gate: shared("gate_proj")?,
            shared_up: shared("up_proj")?,
            shared_down: shared("down_proj")?,
            shared_logit: src.bf_prefix(root, &format!("{prefix}.shared_expert_gate"))?,
            hidden: t.hidden_size as usize,
            inter: t.moe_intermediate_size as usize,
            shared: t.shared_expert_intermediate_size as usize,
        })
    }
    pub(crate) fn routed(
        &self,
        fp8: &Fp8BlockGemm,
        x: &Buffer,
        ids: &[i32],
        scores: &Buffer,
        k: usize,
    ) -> Result<Scratch<u16>> {
        fp8.run_routed_experts(
            x,
            ids,
            scores,
            &self.gate.weights,
            &self.gate.scales,
            &self.up.weights,
            &self.up.scales,
            &self.down.weights,
            &self.down.scales,
            rows(x.len(), self.hidden)?,
            k,
            self.hidden,
            self.inter,
        )
    }
    pub(crate) fn shared(
        &self,
        bf: &mut Bf16Gemm,
        fp8: &Fp8BlockGemm,
        x: &Buffer,
    ) -> Result<(Scratch<u16>, Scratch<u16>)> {
        let n = rows(x.len(), self.hidden)?;
        let (h, i) = (self.hidden, self.shared);
        let stream = fp8.stream();
        let mut gate = workspace::uninit::<u16>(stream, n * i)?;
        let mut up = workspace::uninit::<u16>(stream, n * i)?;
        let mut mid = workspace::uninit::<u16>(stream, n * i)?;
        let mut out = workspace::uninit::<u16>(stream, n * h)?;
        let mut logits = workspace::uninit::<u16>(stream, n)?;
        // Match the same BF16 split-K policy as the reference MLP projections.
        bf.matmul_with_reduction(
            x,
            &self.shared_gate,
            gate.write(),
            n,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        bf.matmul_with_reduction(
            x,
            &self.shared_up,
            up.write(),
            n,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        fp8.swiglu_separate(&gate, &up, mid.write(), n, i)?;
        bf.matmul_nt(&mid, &self.shared_down, out.write(), n, h, i)?;
        bf.matmul_nt(x, &self.shared_logit, logits.write(), n, 1, h)?;
        Ok((out, logits))
    }
}

pub struct HyperWeights {
    norm: Weight<u16>,
    down: Weight<u16>,
    up: Weight<u16>,
    inject: Weight<u16>,
}
impl HyperWeights {
    fn load_prefix(src: &Weights, root: &str, prefix: &str) -> Result<Self> {
        let read = |p: &str| src.bf_prefix(root, &format!("{prefix}.{p}"));
        Ok(Self {
            norm: read("hc_norm")?,
            down: read("input_mix_weight_down")?,
            up: read("input_mix_weight_up")?,
            inject: read("block_inject_weight")?,
        })
    }
}
pub struct DecoderLayer {
    pub attn: HyperWeights,
    pub mlp: HyperWeights,
    router: Weight<u16>,
    experts: Experts,
}
impl DecoderLayer {
    pub fn load(src: &Weights, layer: usize) -> Result<Self> {
        Self::load_prefix(src, layer, "model.language_model")
    }
    pub(crate) fn load_prefix(src: &Weights, layer: usize, root: &str) -> Result<Self> {
        Ok(Self {
            attn: HyperWeights::load_prefix(
                src,
                root,
                &format!("layers.{layer}.attn_hyper_connection"),
            )?,
            mlp: HyperWeights::load_prefix(
                src,
                root,
                &format!("layers.{layer}.mlp_hyper_connection"),
            )?,
            router: src.bf_prefix(root, &format!("layers.{layer}.mlp.gate"))?,
            experts: Experts::load_prefix(src, layer, root)?,
        })
    }
}

pub struct DecoderOps {
    stream: Arc<CudaStream>,
    text: TextOps,
    bf: Bf16Gemm,
    fp8: Fp8BlockGemm,
    route: CudaFunction,
    silu: CudaFunction,
    mix_inject: CudaFunction,
    mix_inject_quant: CudaFunction,
    res_rms: CudaFunction,
    res_rms_m1: CudaFunction,
    combine: CudaFunction,
    combine_inplace: CudaFunction,
    add: CudaFunction,
    h: usize,
    streams: usize,
    eps: f32,
}
pub struct HyperOutput {
    pub mixed: Scratch<u16>,
    pub injection: Scratch<u16>,
}
pub(crate) struct HyperPrequantOutput {
    pub mixed: Scratch<u16>,
    pub injection: Scratch<u16>,
    pub x_fp8: Scratch<u8>,
    pub act_scales: Scratch<f32>,
}
pub struct MoeOutput {
    pub output: Scratch<u16>,
    pub routing: Routing,
    pub routed: Scratch<u16>,
    pub shared: Scratch<u16>,
    pub gate: Scratch<u16>,
}
pub struct Routing {
    pub logits: Scratch<u16>,
    pub ids: Scratch<i32>,
    pub scores: Scratch<u16>,
}
impl DecoderOps {
    pub fn new(stream: Arc<CudaStream>, t: &TextConfig) -> Result<Self> {
        if t.num_experts != 256 || t.num_experts_per_tok != 8 || !t.norm_topk_prob.unwrap_or(true) {
            return Err(RuntimeError::Invalid(
                "expected normalized Qwen4 top-8 of 256".into(),
            ));
        }
        let ctx = stream.context();
        let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let module = ctx.load_module(runtime_ptx(info.compute_capability)?)?;
        Ok(Self {
            stream: stream.clone(),
            text: TextOps::new(stream.clone())?,
            bf: Bf16Gemm::new(stream.clone())?,
            fp8: Fp8BlockGemm::new(ctx, stream.clone())?,
            route: module.load_function("route_256_8")?,
            silu: module.load_function("mix_silu")?,
            mix_inject: module.load_function("mix_mean_and_inject")?,
            mix_inject_quant: module.load_function("mix_mean_inject_and_quant_fp8")?,
            res_rms: module.load_function("residual_and_rms_warp32")?,
            res_rms_m1: module.load_function("residual_and_rms_m1")?,
            combine: module.load_function("inject_residual")?,
            combine_inplace: module.load_function("inject_residual_inplace")?,
            add: module.load_function("add_bf16")?,
            h: t.hidden_size as usize,
            streams: t.hc_count as usize,
            eps: t
                .rms_norm_eps
                .ok_or_else(|| RuntimeError::Invalid("missing rms_norm_eps".into()))?,
        })
    }
    pub fn hyper(&mut self, x: &Buffer, w: &HyperWeights) -> Result<HyperOutput> {
        self.hyper_with_aux(x, w, None)
    }

    pub(crate) fn hyper_with_aux(
        &mut self,
        x: &Buffer,
        w: &HyperWeights,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<HyperOutput> {
        let width = self.h * self.streams;
        let n = rows(x.len(), width)?;
        let norm = self.text.rms_norm(x, &w.norm, self.h, self.eps, None)?;
        self.hyper_from_norm(norm, n, w, aux)
    }

    fn check_residual(&self, x: &Buffer, block: &Buffer, weights: &Buffer) -> Result<usize> {
        let n = rows(x.len(), self.h * self.streams)?;
        if block.len() != n * self.h || weights.len() != n * self.streams {
            return Err(RuntimeError::Invalid("residual shape mismatch".into()));
        }
        Ok(n)
    }

    /// The fused kernel of a single row, for each of the `n` rows that `check_residual` counted.
    fn residual_and_norm_rows(
        &self,
        x: &mut Buffer,
        block: &Buffer,
        weights: &Buffer,
        norm_w: &Buffer,
        n: usize,
    ) -> Result<Scratch<u16>> {
        let norm_width = dim(norm_w.len())?;
        if self.h != 2048 || self.streams != 4 || ![2048, 8192].contains(&norm_width) {
            return Err(RuntimeError::Invalid("unsupported residual shape".into()));
        }
        let mut norm_out = workspace::uninit::<u16>(&self.stream, x.len())?;
        let mut launch = self.stream.launch_builder(&self.res_rms_m1);
        launch
            .arg(x)
            .arg(block)
            .arg(weights)
            .arg(norm_w)
            .arg(norm_out.write())
            .arg(&norm_width)
            .arg(&self.eps);
        // SAFETY: x and norm_out hold `[n, 4, 2048]`, block `[n, 2048]`, weights `[n, 4]`.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (4 * dim(n)?, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(norm_out)
    }

    fn residual_and_norm_inplace(
        &self,
        x: &mut Buffer,
        block: &Buffer,
        weights: &Buffer,
        norm_w: &Buffer,
        fast_m1: bool,
    ) -> Result<(usize, Scratch<u16>)> {
        let n = self.check_residual(x, block, weights)?;
        if n >= 4
            && self.h == 2048
            && self.streams == 4
            && (norm_w.len() == 8192 || norm_w.len() == 2048)
        {
            let total_groups = dim(n * self.streams)?;
            let norm_width = dim(norm_w.len())?;
            let mut norm_out = workspace::uninit::<u16>(&self.stream, x.len())?;
            let mut launch = self.stream.launch_builder(&self.res_rms);
            launch
                .arg(x)
                .arg(block)
                .arg(weights)
                .arg(norm_w)
                .arg(norm_out.write())
                .arg(&total_groups)
                .arg(&norm_width)
                .arg(&self.eps);
            // SAFETY: x/norm_out hold `[n, 4, 2048]`, block holds `[n, 2048]`, weights hold `[n, 4]`.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (total_groups.div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            return Ok((n, norm_out));
        }
        if n == 1
            && fast_m1
            && self.h == 2048
            && self.streams == 4
            && (norm_w.len() == 8192 || norm_w.len() == 2048)
        {
            let norm = self.residual_and_norm_rows(x, block, weights, norm_w, 1)?;
            return Ok((n, norm));
        }
        self.residual_in_place(x, block, weights)?;
        let norm = self.text.rms_norm(x, norm_w, self.h, self.eps, None)?;
        Ok((n, norm))
    }

    pub(crate) fn residual_and_hyper_with_aux(
        &mut self,
        x: &mut Buffer,
        block: &Buffer,
        weights: &Buffer,
        next_w: &HyperWeights,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<HyperOutput> {
        let (n, norm_out) =
            self.residual_and_norm_inplace(x, block, weights, &next_w.norm, aux.is_some())?;
        self.hyper_from_norm(norm_out, n, next_w, aux)
    }

    pub(crate) fn residual_and_hyper_prequant_with_aux(
        &mut self,
        x: &mut Buffer,
        block: &Buffer,
        weights: &Buffer,
        next_w: &HyperWeights,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<HyperPrequantOutput> {
        let (n, norm_out) =
            self.residual_and_norm_inplace(x, block, weights, &next_w.norm, aux.is_some())?;
        self.hyper_from_norm_prequant(norm_out, n, next_w, aux)
    }

    #[allow(clippy::type_complexity)]
    fn hyper_core_from_norm(
        &mut self,
        norm: Scratch<u16>,
        n: usize,
        w: &HyperWeights,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<(Scratch<u16>, Scratch<u16>, Scratch<u16>)> {
        let width = self.h * self.streams;
        let rank = rows(w.down.len(), width)?;
        if w.up.len() != w.down.len() {
            return Err(RuntimeError::Invalid("mixer weight shape mismatch".into()));
        }
        let channels = dim(self.streams)?;
        let low = dim(n * rank)?;

        // Allocate `injection` on `self.stream` BEFORE forking so Workspace leases never overlap.
        let mut injection = workspace::uninit::<u16>(&self.stream, n * self.streams)?;
        let mut v = workspace::uninit::<u16>(&self.stream, n * rank)?;
        let mut logits = workspace::uninit::<u16>(&self.stream, norm.len())?;

        live!(main, self.stream, "hyper_norm");
        if let Some(aux) = aux {
            aux.fork(&self.stream)?;
            live!(aux, aux.stream, "wait_main_hyper");
            aux.bf.matmul_with_reduction(
                &norm,
                &w.inject,
                injection.write(),
                n,
                self.streams,
                width,
                Reduction::LibraryDefault,
            )?;
            live!(aux, aux.stream, "hyper_inject");
            self.bf.matmul_with_reduction(
                &norm,
                &w.down,
                v.write(),
                n,
                rank,
                width,
                Reduction::LibraryDefault,
            )?;
            let mut silu_launch = self.stream.launch_builder(&self.silu);
            silu_launch.arg(&mut v).arg(&low).arg(&channels);
            // SAFETY: kernel bounds each write by the length of v.
            unsafe {
                silu_launch.launch(LaunchConfig::for_num_elems(low))?;
            }
            self.bf
                .matmul_nt(&v, &w.up, logits.write(), n, width, rank)?;
            live!(main, self.stream, "hyper_down_up");
            aux.join(&self.stream)?;
            live!(main, self.stream, "wait_aux_hyper");
        } else {
            self.bf.matmul_with_reduction(
                &norm,
                &w.down,
                v.write(),
                n,
                rank,
                width,
                Reduction::LibraryDefault,
            )?;
            let mut silu_launch = self.stream.launch_builder(&self.silu);
            silu_launch.arg(&mut v).arg(&low).arg(&channels);
            // SAFETY: kernel bounds each write by the length of v.
            unsafe {
                silu_launch.launch(LaunchConfig::for_num_elems(low))?;
            }
            self.bf
                .matmul_nt(&v, &w.up, logits.write(), n, width, rank)?;
            self.bf.matmul_with_reduction(
                &norm,
                &w.inject,
                injection.write(),
                n,
                self.streams,
                width,
                Reduction::LibraryDefault,
            )?;
        }
        Ok((norm, logits, injection))
    }

    /// `hyper_core_from_norm` with the GEMV of a single row for each row of `norm`, so that a row
    /// gets the same bits next to any others. cuBLASLt picks its kernel by the number of rows.
    fn hyper_rows_core(
        &mut self,
        norm: &Buffer,
        n: usize,
        w: &HyperWeights,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<(Scratch<u16>, Scratch<u16>)> {
        let width = self.h * self.streams;
        let rank = rows(w.down.len(), width)?;
        if w.up.len() != w.down.len() {
            return Err(RuntimeError::Invalid("mixer weight shape mismatch".into()));
        }
        let (channels, low) = (dim(self.streams)?, dim(n * rank)?);
        let mut injection = workspace::uninit::<u16>(&self.stream, n * self.streams)?;
        let mut v = workspace::uninit::<u16>(&self.stream, n * rank)?;
        let mut logits = workspace::uninit::<u16>(&self.stream, n * width)?;
        // The buffers are from `self.stream`, before the fork, and stay leased until the join.
        live!(main, self.stream, "hyper_norm");
        aux.fork(&self.stream)?;
        live!(aux, aux.stream, "wait_main_hyper");
        aux.bf
            .matmul_rows(norm, &w.inject, injection.write(), n, self.streams, width)?;
        live!(aux, aux.stream, "hyper_inject");
        self.bf
            .matmul_rows(norm, &w.down, v.write(), n, rank, width)?;
        let mut launch = self.stream.launch_builder(&self.silu);
        launch.arg(&mut v).arg(&low).arg(&channels);
        // SAFETY: kernel bounds each write by the length of v.
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(low))?;
        }
        self.bf
            .matmul_rows(&v, &w.up, logits.write(), n, width, rank)?;
        live!(main, self.stream, "hyper_down_up");
        aux.join(&self.stream)?;
        live!(main, self.stream, "wait_aux_hyper");
        Ok((logits, injection))
    }

    /// `hyper` for the rows of a decode step.
    pub(crate) fn hyper_rows(
        &mut self,
        x: &Buffer,
        w: &HyperWeights,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<HyperOutput> {
        let n = rows(x.len(), self.h * self.streams)?;
        let mut norm = workspace::uninit::<u16>(&self.stream, x.len())?;
        let out = norm.write();
        self.text
            .rms_norm_rows(&self.stream, x, &w.norm, out, self.h, self.eps, n)?;
        let (logits, injection) = self.hyper_rows_core(&norm, n, w, aux)?;
        self.mix(&norm, &logits, injection, n)
    }

    /// Adds a block to its residual, then `hyper_rows`.
    pub(crate) fn residual_and_hyper_rows(
        &mut self,
        x: &mut Buffer,
        block: &Buffer,
        weights: &Buffer,
        next: &HyperWeights,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<HyperOutput> {
        let n = self.check_residual(x, block, weights)?;
        let norm = self.residual_and_norm_rows(x, block, weights, &next.norm, n)?;
        let (logits, injection) = self.hyper_rows_core(&norm, n, next, aux)?;
        self.mix(&norm, &logits, injection, n)
    }

    /// As `residual_and_hyper_rows`, with the mixed rows also quantized for the experts.
    pub(crate) fn residual_and_hyper_prequant_rows(
        &mut self,
        x: &mut Buffer,
        block: &Buffer,
        weights: &Buffer,
        next: &HyperWeights,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<HyperPrequantOutput> {
        let n = self.check_residual(x, block, weights)?;
        let norm = self.residual_and_norm_rows(x, block, weights, &next.norm, n)?;
        let (logits, injection) = self.hyper_rows_core(&norm, n, next, aux)?;
        self.mix_prequant(&norm, &logits, injection, n)
    }

    /// What `residual_and_hyper_prequant_rows` gives the experts, for rows that are mixed already.
    pub(crate) fn prequantized(&self, x: &Buffer) -> Result<HyperPrequantOutput> {
        let n = rows(x.len(), self.h)?;
        let mut mixed = workspace::uninit::<u16>(&self.stream, x.len())?;
        self.stream.memcpy_dtod(x, mixed.write())?;
        let mut x_fp8 = workspace::uninit::<u8>(&self.stream, x.len())?;
        let mut act_scales = workspace::uninit::<f32>(&self.stream, x.len() / 128)?;
        self.fp8
            .quantize_activations(x, x_fp8.write(), act_scales.write(), n, self.h)?;
        Ok(HyperPrequantOutput {
            mixed,
            injection: workspace::uninit::<u16>(&self.stream, n * self.streams)?,
            x_fp8,
            act_scales,
        })
    }

    /// `router` with the kernel of a single row, for each row of `x`.
    pub(crate) fn route_rows(&mut self, x: &Buffer, layer: &DecoderLayer) -> Result<Routing> {
        let n = rows(x.len(), self.h)?;
        let mut logits = workspace::uninit::<u16>(&self.stream, n * 256)?;
        self.bf
            .matmul_rows(x, &layer.router, logits.write(), n, 256, self.h)?;
        select_top8(&self.stream, &self.route, logits)
    }

    fn hyper_from_norm(
        &mut self,
        norm: Scratch<u16>,
        n: usize,
        w: &HyperWeights,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<HyperOutput> {
        let (norm, logits, injection) = self.hyper_core_from_norm(norm, n, w, aux)?;
        self.mix(&norm, &logits, injection, n)
    }

    /// Weighs and averages the streams of each row, and finishes its injection weights.
    fn mix(
        &self,
        norm: &Buffer,
        logits: &Buffer,
        mut injection: Scratch<u16>,
        n: usize,
    ) -> Result<HyperOutput> {
        let channels = dim(self.streams)?;
        let h_u32 = dim(self.h)?;
        let mix_count = dim(n * self.h)?;
        let inj_count = dim(n * self.streams)?;
        let mut mixed = workspace::uninit::<u16>(&self.stream, n * self.h)?;
        let mut launch = self.stream.launch_builder(&self.mix_inject);
        launch
            .arg(norm)
            .arg(logits)
            .arg(mixed.write())
            .arg(&mut injection)
            .arg(&h_u32)
            .arg(&channels)
            .arg(&mix_count)
            .arg(&inj_count);
        let mix_elems = if self.h.is_multiple_of(8) {
            dim((mix_count as usize / 8).max(inj_count as usize))?
        } else {
            mix_count
        };
        // SAFETY: `mix_elems` covers all `[n, hidden / 8]` uint4 elements and `[n, streams]` injections cleanly.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (mix_elems.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        live!(main, self.stream, "hyper_mix");
        Ok(HyperOutput { mixed, injection })
    }

    fn hyper_from_norm_prequant(
        &mut self,
        norm: Scratch<u16>,
        n: usize,
        w: &HyperWeights,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<HyperPrequantOutput> {
        let (norm, logits, injection) = self.hyper_core_from_norm(norm, n, w, aux)?;
        self.mix_prequant(&norm, &logits, injection, n)
    }

    /// `mix`, with the mixed rows also quantized for the experts.
    fn mix_prequant(
        &self,
        norm: &Buffer,
        logits: &Buffer,
        mut injection: Scratch<u16>,
        n: usize,
    ) -> Result<HyperPrequantOutput> {
        if self.h != 2048 || self.streams != 4 {
            return Err(RuntimeError::Invalid(
                "hyper prequant requires H=2048, streams=4".into(),
            ));
        }
        let n_u32 = dim(n)?;
        let mut mixed = workspace::uninit::<u16>(&self.stream, n * self.h)?;
        let mut x_fp8 = workspace::uninit::<u8>(&self.stream, n * self.h)?;
        let mut act_scales = workspace::uninit::<f32>(&self.stream, n * (self.h / 128))?;
        let mut launch = self.stream.launch_builder(&self.mix_inject_quant);
        launch
            .arg(norm)
            .arg(logits)
            .arg(mixed.write())
            .arg(&mut injection)
            .arg(x_fp8.write())
            .arg(act_scales.write())
            .arg(&n_u32);
        // SAFETY: `grid_dim = (2 * n, 1, 1), block_dim = (256, 1, 1)` processes all `16 * n` FP8 blocks and `4 * n` injection weights.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (n_u32 * 2, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        live!(main, self.stream, "hyper_mix");
        Ok(HyperPrequantOutput {
            mixed,
            injection,
            x_fp8,
            act_scales,
        })
    }
    pub(crate) fn residual_in_place(
        &self,
        x: &mut Buffer,
        block: &Buffer,
        weights: &Buffer,
    ) -> Result<()> {
        let n = rows(x.len(), self.h * self.streams)?;
        if block.len() != n * self.h || weights.len() != n * self.streams {
            return Err(RuntimeError::Invalid("residual shape mismatch".into()));
        }
        let (count, h, s) = (dim(x.len())?, dim(self.h)?, dim(self.streams)?);
        let elems = if self.h.is_multiple_of(8) {
            dim(x.len() / 8)?
        } else {
            count
        };
        let mut launch = self.stream.launch_builder(&self.combine_inplace);
        launch
            .arg(x)
            .arg(block)
            .arg(weights)
            .arg(&count)
            .arg(&h)
            .arg(&s);
        // SAFETY: lengths match `[n,s,h]`, `[n,h]`, `[n,s]`.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (elems.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    pub fn residual(&self, x: &Buffer, block: &Buffer, weights: &Buffer) -> Result<Scratch<u16>> {
        let n = rows(x.len(), self.h * self.streams)?;
        if block.len() != n * self.h || weights.len() != n * self.streams {
            return Err(RuntimeError::Invalid("residual shape mismatch".into()));
        }
        let (count, h, s) = (dim(x.len())?, dim(self.h)?, dim(self.streams)?);
        let elems = if self.h.is_multiple_of(8) {
            dim(x.len() / 8)?
        } else {
            count
        };
        let mut out = workspace::uninit::<u16>(&self.stream, x.len())?;
        let mut launch = self.stream.launch_builder(&self.combine);
        launch
            .arg(x)
            .arg(block)
            .arg(weights)
            .arg(&mut out)
            .arg(&count)
            .arg(&h)
            .arg(&s);
        // SAFETY: lengths match [n,s,h], [n,h], [n,s].
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (elems.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(out)
    }
    pub fn router(&mut self, x: &Buffer, layer: &DecoderLayer) -> Result<Routing> {
        if layer.experts.hidden != self.h || layer.experts.gate.weights.len() != 256 {
            return Err(RuntimeError::Invalid(
                "incompatible router and expert dimensions".into(),
            ));
        }
        let n = rows(x.len(), self.h)?;
        let mut logits = workspace::uninit::<u16>(&self.stream, n * 256)?;
        self.bf.matmul_with_reduction(
            x,
            &layer.router,
            logits.write(),
            n,
            256,
            self.h,
            Reduction::LibraryDefault,
        )?;
        select_top8(&self.stream, &self.route, logits)
    }
    pub fn add(&self, a: &Buffer, b: &Buffer) -> Result<Scratch<u16>> {
        if a.len() != b.len() {
            return Err(RuntimeError::Invalid("addition shape mismatch".into()));
        }
        let count = dim(a.len())?;
        let elems = if a.len().is_multiple_of(8) {
            dim(a.len() / 8)?
        } else {
            count
        };
        let mut out = workspace::uninit::<u16>(&self.stream, a.len())?;
        let mut launch = self.stream.launch_builder(&self.add);
        launch.arg(a).arg(b).arg(&mut out).arg(&count);
        // SAFETY: all buffers have count elements.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (elems.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(out)
    }
    fn merge(&self, routed: &Buffer, shared: &Buffer, gate: &Buffer) -> Result<Scratch<u16>> {
        let n = rows(shared.len(), self.h)?;
        if routed.len() != shared.len() || gate.len() != n {
            return Err(RuntimeError::Invalid("gate shape mismatch".into()));
        }
        let mut out = workspace::uninit::<u16>(&self.stream, shared.len())?;
        self.fp8
            .merge_routed_shared(routed, shared, gate, out.write(), n, self.h)?;
        Ok(out)
    }
    pub fn sparse_moe(&mut self, x: &Buffer, layer: &DecoderLayer) -> Result<MoeOutput> {
        let routing = self.router(x, layer)?;
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "router")?;
        let e = &layer.experts;
        let routed = self.fp8.routed_device(
            x,
            &routing.ids,
            &routing.scores,
            &e.gate.weights,
            &e.gate.scales,
            &e.up.weights,
            &e.up.scales,
            &e.down.weights,
            &e.down.scales,
            rows(x.len(), e.hidden)?,
            8,
            e.hidden,
            e.inter,
        )?;
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "moe_routed")?;
        let (shared, gate) = layer.experts.shared(&mut self.bf, &self.fp8, x)?;
        let output = self.merge(&routed, &shared, &gate)?;
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "moe_shared")?;
        Ok(MoeOutput {
            output,
            routing,
            routed,
            shared,
            gate,
        })
    }

    /// Fused MoE inference path combining `expert_weighted_sum` and `merge_routed_shared` into one kernel.
    pub fn sparse_moe_output(&mut self, x: &Buffer, layer: &DecoderLayer) -> Result<Scratch<u16>> {
        self.sparse_moe_output_with_aux(x, layer, None)
    }

    pub(crate) fn sparse_moe_output_with_aux(
        &mut self,
        x: &Buffer,
        layer: &DecoderLayer,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<Scratch<u16>> {
        self.sparse_moe_output_inner(x, None, layer, aux, false)
    }

    pub(crate) fn sparse_moe_output_prequant_with_aux(
        &mut self,
        x: &Buffer,
        x_fp8: &CudaSlice<u8>,
        act_scales: &CudaSlice<f32>,
        layer: &DecoderLayer,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<Scratch<u16>> {
        self.sparse_moe_output_inner(x, Some((x_fp8, act_scales)), layer, aux, false)
    }

    /// The experts for the rows of a decode step.
    pub(crate) fn sparse_moe_rows(
        &mut self,
        x: &HyperPrequantOutput,
        layer: &DecoderLayer,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<Scratch<u16>> {
        let prequant = Some((&*x.x_fp8, &*x.act_scales));
        self.sparse_moe_output_inner(&x.mixed, prequant, layer, Some(aux), true)
    }

    fn sparse_moe_output_inner(
        &mut self,
        x: &Buffer,
        prequant: Option<(&CudaSlice<u8>, &CudaSlice<f32>)>,
        layer: &DecoderLayer,
        aux: Option<&mut crate::exec::AuxBranch>,
        rows_alike: bool,
    ) -> Result<Scratch<u16>> {
        let e = &layer.experts;
        let num_tokens = rows(x.len(), e.hidden)?;
        // Whether every row gets the kernels of a single one.
        let single = num_tokens == 1 || rows_alike;
        if let Some(aux) = aux {
            // Suballocate all `aux` buffers on `self.stream` BEFORE fork and keep alive past join.
            let (h, i) = (e.hidden, e.shared);
            let mut keep_s_gate: Option<Scratch<u16>> = None;
            let mut keep_s_up: Option<Scratch<u16>> = None;
            let mut s_mid = workspace::uninit::<u16>(&self.stream, num_tokens * i)?;
            let mut shared = workspace::uninit::<u16>(&self.stream, num_tokens * h)?;
            let mut gate = workspace::uninit::<u16>(&self.stream, num_tokens)?;
            if single {
                aux.fork(&self.stream)?;
                live!(aux, aux.stream, "wait_main_moe");
                aux.bf.shared_gate_up_swiglu_logit_rows(
                    x,
                    &e.shared_gate,
                    &e.shared_up,
                    &e.shared_logit,
                    s_mid.write(),
                    gate.write(),
                    num_tokens,
                    i,
                    h,
                )?;
                aux.bf
                    .matmul_rows(&s_mid, &e.shared_down, shared.write(), num_tokens, h, i)?;
            } else {
                let mut s_gate = workspace::uninit::<u16>(&self.stream, num_tokens * i)?;
                let mut s_up = workspace::uninit::<u16>(&self.stream, num_tokens * i)?;
                aux.fork(&self.stream)?;
                live!(aux, aux.stream, "wait_main_moe");
                aux.bf.matmul_with_reduction(
                    x,
                    &e.shared_gate,
                    s_gate.write(),
                    num_tokens,
                    i,
                    h,
                    Reduction::LibraryDefault,
                )?;
                aux.bf.matmul_with_reduction(
                    x,
                    &e.shared_up,
                    s_up.write(),
                    num_tokens,
                    i,
                    h,
                    Reduction::LibraryDefault,
                )?;
                self.fp8.swiglu_separate_on(
                    &aux.stream,
                    &s_gate,
                    &s_up,
                    s_mid.write(),
                    num_tokens,
                    i,
                )?;
                aux.bf
                    .matmul_nt(&s_mid, &e.shared_down, shared.write(), num_tokens, h, i)?;
                aux.bf
                    .matmul_nt(x, &e.shared_logit, gate.write(), num_tokens, 1, h)?;
                keep_s_gate = Some(s_gate);
                keep_s_up = Some(s_up);
            }
            live!(aux, aux.stream, "moe_shared");

            let routing = if single {
                self.route_rows(x, layer)?
            } else {
                self.router(x, layer)?
            };
            live!(main, self.stream, "moe_router");
            let down_out = match prequant {
                Some((x_fp8, act_scales)) => {
                    if single {
                        self.fp8.routed_down_outputs_m1_fast(
                            x_fp8,
                            act_scales,
                            &routing.ids,
                            &routing.scores,
                            &e.gate.weights,
                            &e.gate.scales,
                            &e.up.weights,
                            &e.up.scales,
                            &e.down.weights,
                            &e.down.scales,
                            num_tokens,
                            8,
                            e.hidden,
                            e.inter,
                        )?
                    } else {
                        self.fp8.routed_down_outputs_prequant(
                            x_fp8,
                            act_scales,
                            &routing.ids,
                            &routing.scores,
                            &e.gate.weights,
                            &e.gate.scales,
                            &e.up.weights,
                            &e.up.scales,
                            &e.down.weights,
                            &e.down.scales,
                            num_tokens,
                            8,
                            e.hidden,
                            e.inter,
                        )?
                    }
                }
                None => self.fp8.routed_down_outputs(
                    x,
                    &routing.ids,
                    &routing.scores,
                    &e.gate.weights,
                    &e.gate.scales,
                    &e.up.weights,
                    &e.up.scales,
                    &e.down.weights,
                    &e.down.scales,
                    num_tokens,
                    8,
                    e.hidden,
                    e.inter,
                )?,
            };
            live!(main, self.stream, "moe_routed");
            aux.join(&self.stream)?;
            live!(main, self.stream, "wait_aux_moe");
            drop((keep_s_gate, keep_s_up));

            let mut output = workspace::uninit::<u16>(&self.stream, shared.len())?;
            self.fp8.expert_weighted_sum_merge(
                &down_out,
                &routing.scores,
                &shared,
                &gate,
                output.write(),
                num_tokens,
                8,
                e.hidden,
            )?;
            live!(main, self.stream, "moe_merge");
            return Ok(output);
        }

        let routing = self.router(x, layer)?;
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "router")?;
        let down_out = match prequant {
            Some((x_fp8, act_scales)) => self.fp8.routed_down_outputs_prequant(
                x_fp8,
                act_scales,
                &routing.ids,
                &routing.scores,
                &e.gate.weights,
                &e.gate.scales,
                &e.up.weights,
                &e.up.scales,
                &e.down.weights,
                &e.down.scales,
                num_tokens,
                8,
                e.hidden,
                e.inter,
            )?,
            None => self.fp8.routed_down_outputs(
                x,
                &routing.ids,
                &routing.scores,
                &e.gate.weights,
                &e.gate.scales,
                &e.up.weights,
                &e.up.scales,
                &e.down.weights,
                &e.down.scales,
                num_tokens,
                8,
                e.hidden,
                e.inter,
            )?,
        };
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "moe_routed")?;
        let (shared, gate) = layer.experts.shared(&mut self.bf, &self.fp8, x)?;
        let mut output = workspace::uninit::<u16>(&self.stream, shared.len())?;
        self.fp8.expert_weighted_sum_merge(
            &down_out,
            &routing.scores,
            &shared,
            &gate,
            output.write(),
            num_tokens,
            8,
            e.hidden,
        )?;
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "moe_shared")?;
        Ok(output)
    }
}

fn select_top8(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    logits: Scratch<u16>,
) -> Result<Routing> {
    let n = rows(logits.len(), 256)?;
    let n_u32 = dim(n)?;
    let mut ids = workspace::uninit::<i32>(stream, n * 8)?;
    let mut scores = workspace::uninit::<u16>(stream, n * 8)?;
    let mut launch = stream.launch_builder(kernel);
    launch
        .arg(&logits)
        .arg(&mut ids)
        .arg(&mut scores)
        .arg(&n_u32);
    // SAFETY: one warp of 32 lanes per row of 256 inputs; 8 warps per block.
    unsafe {
        launch.launch(LaunchConfig {
            grid_dim: (dim(n.div_ceil(8))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })?;
    }
    Ok(Routing {
        logits,
        ids,
        scores,
    })
}

#[derive(Default)]
struct Report {
    routed: Metrics,
    shared: Metrics,
    gate: Metrics,
    mixed: Metrics,
    injection: Metrics,
    logits: Metrics,
    scores: Metrics,
    tokens: usize,
    changed: usize,
    ties: usize,
    checked: usize,
    moe_rel: f64,
    moe_peak: f64,
    layer_rel: f64,
    layer_peak: f64,
}

fn limit<'a>(tol: &'a ToleranceFile, key: &str) -> Result<&'a crate::replay::BlockLimit> {
    tol.blocks
        .get(key)
        .and_then(|v| v.limit.as_ref())
        .ok_or_else(|| RuntimeError::Invalid(format!("missing limit for {key}")))
}

// Check both sides of a substitution against the saved eighth logit.
// Scores are comparable only after matching by ID on equal expert sets.
pub(crate) fn compare_sets(
    actual: &[i32],
    expected: &[i64],
    saved: &[u16],
    cut: f64,
) -> Result<Option<[usize; 8]>> {
    if actual.len() != 8
        || expected.len() != 8
        || saved.len() != 256
        || actual.iter().any(|i| !(0..256).contains(i))
        || expected.iter().any(|i| !(0..256).contains(i))
    {
        return Err(RuntimeError::Verification(
            "invalid top-8 dimensions or IDs".into(),
        ));
    }
    let mut a = [0usize; 8];
    let mut b = [0usize; 8];
    for i in 0..8 {
        a[i] = actual[i] as usize;
        b[i] = expected[i] as usize;
    }
    a.sort_unstable();
    b.sort_unstable();
    if a.windows(2).chain(b.windows(2)).any(|p| p[0] == p[1]) {
        return Err(RuntimeError::Verification("duplicate expert".into()));
    }
    if a == b {
        return Ok(Some(std::array::from_fn(|i| {
            actual
                .iter()
                .position(|&v| v as i64 == expected[i])
                .unwrap()
        })));
    }
    let score = |id: usize| bf16_to_f32(saved[id]) as f64;
    let boundary = b.iter().map(|&id| score(id)).fold(f64::INFINITY, f64::min);
    for &id in a.iter().chain(&b) {
        if a.contains(&id) != b.contains(&id) && (score(id) - boundary).abs() > cut {
            return Err(RuntimeError::Verification(format!(
                "expert {id} outside router boundary {boundary} +/- {cut}"
            )));
        }
    }
    Ok(None)
}

impl Report {
    fn router(
        &mut self,
        stream: &Arc<CudaStream>,
        routing: &Routing,
        file: &mut SavedTensors,
        at: &str,
        tol: &ToleranceFile,
    ) -> Result<()> {
        let cut = tol
            .router_logit_limit
            .ok_or_else(|| RuntimeError::Invalid("missing router_logit_limit".into()))?;
        let logits = stream.clone_dtoh(&routing.logits)?;
        let scores = stream.clone_dtoh(&routing.scores)?;
        let selected = stream.clone_dtoh(&routing.ids)?;
        let (_, saved) = file.read_bf16(&format!("{at}mlp.gate.out.0"))?;
        let (_, weights) = file.read_bf16(&format!("{at}mlp.gate.out.1"))?;
        let (_, ids) = file.read_i64(&format!("{at}mlp.gate.out.2"))?;
        self.logits.check(
            "router.logits",
            &logits,
            &saved,
            limit(tol, "router.logits")?,
        )?;
        if ids.len() != routing.ids.len()
            || weights.len() != scores.len()
            || ids.len() != scores.len()
            || saved.len() != ids.len() * 32
        {
            return Err(RuntimeError::Verification("router shape mismatch".into()));
        }
        let mut got = Vec::new();
        let mut want = Vec::new();
        for (i, row) in saved.as_chunks::<256>().0.iter().enumerate() {
            let s = i * 8..i * 8 + 8;
            let order = compare_sets(&selected[s.clone()], &ids[s.clone()], row, cut)?;
            let threshold = row[ids[i * 8 + 7] as usize];
            self.ties += usize::from(
                row.iter()
                    .filter(|&&v| bf16_to_f32(v) >= bf16_to_f32(threshold))
                    .count()
                    > 8,
            );
            self.tokens += 1;
            if let Some(order) = order {
                got.extend(order.iter().map(|&j| scores[i * 8 + j]));
                want.extend_from_slice(&weights[s]);
            } else {
                self.changed += 1;
            }
        }
        if !got.is_empty() {
            self.scores
                .check("router.scores", &got, &want, limit(tol, "router.scores")?)?;
        }
        Ok(())
    }

    fn hyper(
        &mut self,
        stream: &Arc<CudaStream>,
        y: &HyperOutput,
        file: &mut SavedTensors,
        prefix: &str,
        tol: &ToleranceFile,
    ) -> Result<()> {
        for (name, key, output, metric) in [
            ("hyper_connection.mixed", "out.0", &y.mixed, &mut self.mixed),
            (
                "hyper_connection.injection",
                "out.2",
                &y.injection,
                &mut self.injection,
            ),
        ] {
            metric.check(
                name,
                &stream.clone_dtoh(output)?,
                &file.read_bf16(&format!("{prefix}.{key}"))?.1,
                limit(tol, name)?,
            )?;
        }
        Ok(())
    }
}

pub fn replay_decoder(
    dir: &Path,
    reference: &Path,
    gpu: usize,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    replay_decoder_with(dir, reference, gpu, &ReplayOptions::default(), summary)
}

/// As [`replay_decoder`], for what `options` ask for. These blocks see no position and no image,
/// only the rows that the reference saved.
pub fn replay_decoder_with(
    dir: &Path,
    reference: &Path,
    gpu: usize,
    options: &ReplayOptions<'_>,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    let (cfg, manifest) = Manifest::read(dir, Identity::default())?;
    let t = &cfg.text_config;
    let run: RunReport = serde_json::from_slice(&fs::read(reference.join("run.json"))?)?;
    let tol: ToleranceFile = serde_json::from_slice(&fs::read(reference.join("tolerance.json"))?)?;
    if run.run.layers != t.num_hidden_layers || run.run.prompts.is_empty() {
        return Err(RuntimeError::Invalid("incomplete decoder reference".into()));
    }
    let prompts = options.prompts(run)?;
    let layers = options.layers(t.num_hidden_layers)?;
    let ctx = CudaContext::new(gpu)?;
    let stream = ctx.new_stream()?;
    println!("GPU {}", GpuDeviceInfo::probe(&ctx, gpu)?.name);
    let mut ops = DecoderOps::new(stream.clone(), t)?;
    let mut report = Report::default();
    let mut windows = crate::weights::ReplayWindows::new(dir, &manifest, &stream);
    for i in layers.clone() {
        let kind = &t.layer_types[i];
        let pool = windows.layer(i)?;
        let workspace = crate::workspace::Workspace::new(&pool)?;
        let _guard = workspace.enter();
        let layer = DecoderLayer::load(&pool, i)?;
        let at = format!("layers.{i}.");
        let attn = format!("{at}attn_hyper_connection");
        let mlp = format!("{at}mlp_hyper_connection");
        for prompt in &prompts {
            let _room = room_for(prompt.ids.len());
            for step in ["prefill", "decode"] {
                let path = reference
                    .join(&prompt.name)
                    .join(step)
                    .join(format!("layer_{i:02}.safetensors"));
                let mut file = SavedTensors::open(&path)?;
                let upload = |file: &mut SavedTensors, key: &str| -> Result<Buffer> {
                    Ok(stream.clone_htod(&file.read_bf16(key)?.1)?)
                };
                let x = upload(&mut file, &format!("{attn}.in.0"))?;
                let a = ops.hyper(&x, &layer.attn)?;
                report.hyper(&stream, &a, &mut file, &attn, &tol)?;
                let key = match kind {
                    LayerType::LinearAttention => "linear_attn.out",
                    LayerType::FullAttention => "self_attn.out.0",
                };
                let attention = upload(&mut file, &format!("{at}{key}"))?;
                let middle = ops.residual(&x, &attention, &a.injection)?;
                let (_, saved_middle) = file.read_bf16(&format!("{mlp}.in.0"))?;
                let inject = upload(&mut file, &format!("{attn}.out.2"))?;
                exact(
                    "attention residual",
                    &stream.clone_dtoh(&ops.residual(&x, &attention, &inject)?)?,
                    &saved_middle,
                )?;
                let m = ops.hyper(&middle, &layer.mlp)?;
                report.hyper(&stream, &m, &mut file, &mlp, &tol)?;
                let live = ops.sparse_moe(&m.mixed, &layer)?;
                let before = report.changed;
                report.router(&stream, &live.routing, &mut file, &at, &tol)?;
                let moe = live.output;
                let y = ops.residual(&middle, &moe, &m.injection)?;
                // If a legal tie changes routing, check the isolated expert
                // kernel with the reference routes instead of dropping the case.
                let checked_routed = if report.changed == before {
                    live.routed
                } else {
                    let ids = file.read_i64(&format!("{at}mlp.gate.out.2"))?.1;
                    let ids: Vec<_> = ids.into_iter().map(|id| id as i32).collect();
                    let scores = upload(&mut file, &format!("{at}mlp.gate.out.1"))?;
                    let input = upload(&mut file, &format!("{at}mlp.gate.in.0"))?;
                    layer.experts.routed(&ops.fp8, &input, &ids, &scores, 8)?
                };
                report.routed.check(
                    "experts.out",
                    &stream.clone_dtoh(&checked_routed)?,
                    &file.read_bf16(&format!("{at}mlp.experts.out"))?.1,
                    limit(&tol, "experts.out")?,
                )?;
                report.shared.check(
                    "shared_expert.out",
                    &stream.clone_dtoh(&live.shared)?,
                    &file.read_bf16(&format!("{at}mlp.shared_expert.out"))?.1,
                    limit(&tol, "shared_expert.out")?,
                )?;
                report.gate.check(
                    "shared_expert.gate",
                    &stream.clone_dtoh(&live.gate)?,
                    &file
                        .read_bf16(&format!("{at}mlp.shared_expert_gate.out"))?
                        .1,
                    limit(&tol, "shared_expert.gate")?,
                )?;
                let (_, want_moe) = file.read_bf16(&format!("{at}mlp.out"))?;
                let (_, want_y) = file.read_bf16(&format!("{at}out"))?;
                // No aggregate MoE limit was calibrated. Verify composition bitwise
                // on isolated operands and record live-route drift separately.
                let routed = upload(&mut file, &format!("{at}mlp.experts.out"))?;
                let shared = upload(&mut file, &format!("{at}mlp.shared_expert.out"))?;
                let gate = upload(&mut file, &format!("{at}mlp.shared_expert_gate.out"))?;
                let merged = ops.merge(&routed, &shared, &gate)?;
                exact("SparseMoE merge", &stream.clone_dtoh(&merged)?, &want_moe)?;
                let inject = upload(&mut file, &format!("{mlp}.out.2"))?;
                let residual =
                    ops.residual(&stream.clone_htod(&saved_middle)?, &merged, &inject)?;
                exact("MLP residual", &stream.clone_dtoh(&residual)?, &want_y)?;
                let d = diff_bf16(&stream.clone_dtoh(&moe)?, &want_moe)?;
                report.moe_rel = report.moe_rel.max(d.rel_l2);
                report.moe_peak = report.moe_peak.max(d.peak);
                let d = diff_bf16(&stream.clone_dtoh(&y)?, &want_y)?;
                report.layer_rel = report.layer_rel.max(d.rel_l2);
                report.layer_peak = report.layer_peak.max(d.peak);
                report.checked += 1;
            }
        }
        println!(
            "layer={i} cases={} positions={} changed={}",
            report.checked, report.tokens, report.changed
        );
    }
    ctx.check_err()?;
    let expected_positions: usize =
        prompts.iter().map(|p| p.ids.len() + 1).sum::<usize>() * layers.len();
    if report.tokens != expected_positions || report.checked != 2 * prompts.len() * layers.len() {
        return Err(RuntimeError::Verification(
            "incomplete decoder coverage".into(),
        ));
    }
    summary.exact("matching_router_sets", report.tokens - report.changed);
    summary.exact("merge", report.checked);
    summary.exact("residual", 2 * report.checked);
    summary.add("moe", report.checked, report.moe_rel, report.moe_peak);
    summary.add("layer", report.checked, report.layer_rel, report.layer_peak);
    report.routed.report(summary, "ROUTED_OK");
    report.shared.report(summary, "SHARED_OK");
    report.gate.report(summary, "GATE_OK");
    report.mixed.report(summary, "MIXED_OK");
    report.injection.report(summary, "INJECTION_OK");
    report.logits.report(summary, "LOGITS_OK");
    report.scores.report(summary, "SCORES_OK");
    println!(
        "ROUTER_OK positions={} ties={} changed={}",
        report.tokens, report.ties, report.changed
    );
    println!(
        "COMPOSE_OK cases={} residuals={}",
        report.checked,
        report.checked * 2
    );
    println!(
        "LIVE_DRIFT moe_rel={} moe_peak={} layer_rel={} layer_peak={}",
        report.moe_rel, report.moe_peak, report.layer_rel, report.layer_peak
    );
    Ok(())
}

#[cfg(any(test, feature = "testing"))]
pub(crate) mod testing {
    use super::*;
    use crate::step::testing::noise;
    use cudarc::driver::DevicePtr;

    /// What the experts of a made-up layer read. It has to outlive them.
    pub struct ExpertBytes {
        bytes: CudaSlice<u8>,
        scales: CudaSlice<f32>,
    }
    impl ExpertBytes {
        pub fn new(s: &Arc<CudaStream>, t: &TextConfig) -> Result<Self> {
            let len = (t.moe_intermediate_size * t.hidden_size) as usize;
            let bytes: Vec<u8> = (0..len + 256 * 64)
                .map(|i| ((i * 37 + i / 251) % 0x70) as u8 | ((i % 3 == 0) as u8) << 7)
                .collect();
            Ok(Self {
                bytes: s.clone_htod(&bytes)?,
                scales: s.clone_htod(&vec![0.01f32; len / (128 * 128)])?,
            })
        }
    }

    /// A decoder layer of noise. All experts of a projection read one pool of bytes, each from a
    /// place of its own.
    pub fn layer(
        s: &Arc<CudaStream>,
        t: &TextConfig,
        pool: &ExpertBytes,
        seed: u64,
    ) -> Result<DecoderLayer> {
        const H: usize = 2048;
        const W: usize = 4 * H;
        let w = |len: usize, at: u64| noise(s, len, seed + at).map(Weight::from);
        let hyper = |at: u64| -> Result<HyperWeights> {
            Ok(HyperWeights {
                norm: w(W, at)?,
                down: w(256 * W, at + 1)?,
                up: w(256 * W, at + 2)?,
                inject: w(4 * W, at + 3)?,
            })
        };
        let projection = |shift: u64| -> Result<Projection> {
            let at = |e: u64| pool.bytes.device_ptr(s).0 + (e * 5 + shift) % 256 * 64;
            let ids: Vec<u64> = (0..256).map(at).collect();
            Ok(Projection {
                weights: s.clone_htod(&ids)?,
                scales: s.clone_htod(&[pool.scales.device_ptr(s).0; 256])?,
                _pool: None,
            })
        };
        let shared = t.shared_expert_intermediate_size as usize;
        Ok(DecoderLayer {
            attn: hyper(10)?,
            mlp: hyper(20)?,
            router: w(256 * H, 30)?,
            experts: Experts {
                gate: projection(0)?,
                up: projection(1)?,
                down: projection(2)?,
                shared_gate: w(shared * H, 31)?,
                shared_up: w(shared * H, 32)?,
                shared_down: w(shared * H, 33)?,
                shared_logit: w(H, 34)?,
                hidden: H,
                inter: t.moe_intermediate_size as usize,
                shared,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;

    #[test]
    fn router_permutations_and_tie_boundary() {
        let expected = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut logits = [bf(0.); 256];
        logits[0] = bf(2.);
        let order = compare_sets(&[1, 0, 2, 3, 4, 5, 6, 7], &expected, &logits, 0.25).unwrap();
        assert_eq!(order, Some([1, 0, 2, 3, 4, 5, 6, 7]));
        logits[8] = bf(-0.25);
        let swap = [0, 1, 2, 3, 4, 5, 6, 8];
        assert_eq!(compare_sets(&swap, &expected, &logits, 0.25).unwrap(), None);
        logits[8] = bf(-0.5);
        assert!(compare_sets(&swap, &expected, &logits, 0.25).is_err());
        assert!(compare_sets(&[8, 1, 2, 3, 4, 5, 6, 7], &expected, &[bf(0.); 256], 0.25).is_ok());
        logits[8] = bf(0.);
        assert!(compare_sets(&[8, 1, 2, 3, 4, 5, 6, 7], &expected, &logits, 0.25).is_err());
        assert!(compare_sets(&[0; 8], &expected, &logits, 0.25).is_err());
        assert!(compare_sets(&[256; 8], &expected, &logits, 0.25).is_err());
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_router_handles_ties_and_extreme_logits() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let info = GpuDeviceInfo::probe(&ctx, 0)?;
        let module = ctx.load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            info.compute_capability,
        )?)?;
        let kernel = module.load_function("route_256_8")?;
        let mut x = vec![bf(-1000.); 512];
        x[511] = bf(1000.);
        let r = select_top8(&stream, &kernel, stream.clone_htod(&x)?.into())?;
        let ids = stream.clone_dtoh(&r.ids)?;
        let p = stream.clone_dtoh(&r.scores)?;
        assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6, 7, 255, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(&p[..8], &[bf(0.125); 8]);
        assert_eq!(p[8], bf(1.));
        assert_eq!(&p[9..], &[0; 7]);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_mix_mean_and_inject_matches_separate_kernels_bit_exact() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let info = GpuDeviceInfo::probe(&ctx, 0)?;
        let module = ctx.load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            info.compute_capability,
        )?)?;
        let mean_fn = module.load_function("mix_mean")?;
        let inj_fn = module.load_function("injection_weights")?;
        let fused_fn = module.load_function("mix_mean_and_inject")?;
        let (n, hidden, streams) = (7u32, 2048u32, 4u32);
        let mix_count = n * hidden;
        let inj_count = n * streams;
        let x_h: Vec<u16> = (0..(n * hidden * streams) as usize)
            .map(|i| bf(((i * 7 % 29) as f32 - 14.0) * 0.1))
            .collect();
        let l_h: Vec<u16> = (0..(n * hidden * streams) as usize)
            .map(|i| bf(((i * 3 % 23) as f32 - 11.0) * 0.1))
            .collect();
        let i_h: Vec<u16> = (0..inj_count as usize)
            .map(|i| bf(((i * 5 % 19) as f32 - 9.0) * 0.2))
            .collect();
        let d_x = stream.clone_htod(&x_h)?;
        let d_l = stream.clone_htod(&l_h)?;
        let mut d_i_ref = stream.clone_htod(&i_h)?;
        let mut d_i_fused = stream.clone_htod(&i_h)?;
        let mut d_y_ref = stream.alloc_zeros::<u16>(mix_count as usize)?;
        let mut d_y_fused = stream.alloc_zeros::<u16>(mix_count as usize)?;
        let mut l1 = stream.launch_builder(&mean_fn);
        l1.arg(&d_x)
            .arg(&d_l)
            .arg(&mut d_y_ref)
            .arg(&hidden)
            .arg(&streams)
            .arg(&mix_count);
        unsafe {
            l1.launch(LaunchConfig::for_num_elems(mix_count))?;
        }
        let mut l2 = stream.launch_builder(&inj_fn);
        l2.arg(&mut d_i_ref).arg(&inj_count).arg(&streams);
        unsafe {
            l2.launch(LaunchConfig::for_num_elems(inj_count))?;
        }
        let mut lf = stream.launch_builder(&fused_fn);
        lf.arg(&d_x)
            .arg(&d_l)
            .arg(&mut d_y_fused)
            .arg(&mut d_i_fused)
            .arg(&hidden)
            .arg(&streams)
            .arg(&mix_count)
            .arg(&inj_count);
        unsafe {
            lf.launch(LaunchConfig::for_num_elems(mix_count))?;
        }
        assert_eq!(stream.clone_dtoh(&d_y_fused)?, stream.clone_dtoh(&d_y_ref)?);
        assert_eq!(stream.clone_dtoh(&d_i_fused)?, stream.clone_dtoh(&d_i_ref)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_sparse_moe_with_aux_and_cuda_graph_bit_exact() -> Result<()> {
        use crate::exec::{AuxBranch, CuGraphExec};
        use cudarc::driver::DevicePtr;
        use rllm_checkpoint::fp8::f32_to_fp8_e4m3_rne as fp8;

        let ctx = CudaContext::new(0)?;
        // SAFETY: test owns single main + aux stream synchronized explicitly.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let info = GpuDeviceInfo::probe(&ctx, 0)?;
        let module = ctx.load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            info.compute_capability,
        )?)?;
        let route_fn = module.load_function("route_256_8")?;
        let mut main_bf = Bf16Gemm::new(stream.clone())?;
        let fp8_ops = Fp8BlockGemm::new(&ctx, stream.clone())?;
        let mut aux = AuxBranch::new(&ctx)?;
        let (h, i) = (256usize, 256usize);

        let router_w = stream.clone_htod(
            &(0..256 * h)
                .map(|k| bf(((k * 5 % 29) as f32 - 14.0) * 0.02))
                .collect::<Vec<_>>(),
        )?;
        let shared_gate = stream.clone_htod(
            &(0..i * h)
                .map(|k| bf(((k * 3 % 19) as f32 - 9.0) * 0.03))
                .collect::<Vec<_>>(),
        )?;
        let shared_up = stream.clone_htod(
            &(0..i * h)
                .map(|k| bf(((k * 7 % 23) as f32 - 11.0) * 0.03))
                .collect::<Vec<_>>(),
        )?;
        let shared_down = stream.clone_htod(
            &(0..h * i)
                .map(|k| bf(((k * 11 % 17) as f32 - 8.0) * 0.02))
                .collect::<Vec<_>>(),
        )?;
        let shared_logit = stream.clone_htod(
            &(0..h)
                .map(|k| bf(((k * 13 % 21) as f32 - 10.0) * 0.05))
                .collect::<Vec<_>>(),
        )?;

        type ExpertProj = (
            Vec<CudaSlice<u8>>,
            Vec<CudaSlice<f32>>,
            CudaSlice<u64>,
            CudaSlice<u64>,
        );
        let make_experts = |salt: usize| -> Result<ExpertProj> {
            let mut ws = Vec::with_capacity(256);
            let mut ss = Vec::with_capacity(256);
            let mut wp = Vec::with_capacity(256);
            let mut sp = Vec::with_capacity(256);
            for e in 0..256 {
                let w: Vec<u8> = (0..i * h)
                    .map(|k| fp8((((k + e * 7 + salt) % 19) as f32 - 9.0) * 0.125))
                    .collect();
                let sc: Vec<f32> = (0..(i / 128) * (h / 128))
                    .map(|k| 0.25 + ((k + e) % 3) as f32 * 0.125)
                    .collect();
                let wd = stream.clone_htod(&w)?;
                let sd = stream.clone_htod(&sc)?;
                wp.push(wd.device_ptr(&stream).0);
                sp.push(sd.device_ptr(&stream).0);
                ws.push(wd);
                ss.push(sd);
            }
            Ok((ws, ss, stream.clone_htod(&wp)?, stream.clone_htod(&sp)?))
        };
        let (_gw, _gs, g_ptrs, g_sptrs) = make_experts(1)?;
        let (_uw, _us, u_ptrs, u_sptrs) = make_experts(5)?;
        let (_dw, _ds, d_ptrs, d_sptrs) = make_experts(9)?;

        let x_h: Vec<u16> = (0..h)
            .map(|k| bf(((k * 9 % 25) as f32 - 12.0) * 0.1))
            .collect();
        let d_x: CudaSlice<u16> = stream.clone_htod(&x_h)?;

        // Sequential single-stream reference matching DecoderOps::sparse_moe_output.
        let mut ref_logits = stream.alloc_zeros::<u16>(256)?;
        main_bf.matmul_with_reduction(
            &d_x,
            &router_w,
            &mut ref_logits,
            1,
            256,
            h,
            Reduction::LibraryDefault,
        )?;
        let ref_routing = select_top8(&stream, &route_fn, ref_logits.into())?;
        let ref_down = fp8_ops.routed_down_outputs(
            &d_x,
            &ref_routing.ids,
            &ref_routing.scores,
            &g_ptrs,
            &g_sptrs,
            &u_ptrs,
            &u_sptrs,
            &d_ptrs,
            &d_sptrs,
            1,
            8,
            h,
            i,
        )?;
        let mut r_sg = stream.alloc_zeros::<u16>(i)?;
        let mut r_su = stream.alloc_zeros::<u16>(i)?;
        let mut r_sm = stream.alloc_zeros::<u16>(i)?;
        let mut r_sh = stream.alloc_zeros::<u16>(h)?;
        let mut r_gt = stream.alloc_zeros::<u16>(1)?;
        main_bf.matmul_with_reduction(
            &d_x,
            &shared_gate,
            &mut r_sg,
            1,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        main_bf.matmul_with_reduction(
            &d_x,
            &shared_up,
            &mut r_su,
            1,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        fp8_ops.swiglu_separate(&r_sg, &r_su, &mut r_sm, 1, i)?;
        main_bf.matmul_nt(&r_sm, &shared_down, &mut r_sh, 1, h, i)?;
        main_bf.matmul_nt(&d_x, &shared_logit, &mut r_gt, 1, 1, h)?;
        let mut ref_out = stream.alloc_zeros::<u16>(h)?;
        fp8_ops.expert_weighted_sum_merge(
            &ref_down,
            &ref_routing.scores,
            &r_sh,
            &r_gt,
            &mut ref_out,
            1,
            8,
            h,
        )?;
        stream.synchronize()?;
        let want = stream.clone_dtoh(&ref_out)?;

        // Graph-safe AuxBranch step mirrors sparse_moe_output_with_aux (including swiglu_separate_on).
        let mut a_sg = stream.alloc_zeros::<u16>(i)?;
        let mut a_su = stream.alloc_zeros::<u16>(i)?;
        let mut a_sm = stream.alloc_zeros::<u16>(i)?;
        let mut a_sh = stream.alloc_zeros::<u16>(h)?;
        let mut a_gt = stream.alloc_zeros::<u16>(1)?;
        let mut a_rlog = stream.alloc_zeros::<u16>(256)?;
        let mut a_rids = stream.alloc_zeros::<i32>(8)?;
        let mut a_rscores = stream.alloc_zeros::<u16>(8)?;
        let mut a_out = stream.alloc_zeros::<u16>(h)?;

        let exec = {
            let mut run_aux = || -> Result<()> {
                aux.fork(&stream)?;
                aux.bf.matmul_with_reduction(
                    &d_x,
                    &shared_gate,
                    &mut a_sg,
                    1,
                    i,
                    h,
                    Reduction::LibraryDefault,
                )?;
                aux.bf.matmul_with_reduction(
                    &d_x,
                    &shared_up,
                    &mut a_su,
                    1,
                    i,
                    h,
                    Reduction::LibraryDefault,
                )?;
                fp8_ops.swiglu_separate_on(&aux.stream, &a_sg, &a_su, &mut a_sm, 1, i)?;
                aux.bf.matmul_nt(&a_sm, &shared_down, &mut a_sh, 1, h, i)?;
                aux.bf.matmul_nt(&d_x, &shared_logit, &mut a_gt, 1, 1, h)?;

                main_bf.matmul_with_reduction(
                    &d_x,
                    &router_w,
                    &mut a_rlog,
                    1,
                    256,
                    h,
                    Reduction::LibraryDefault,
                )?;
                let one_u32 = 1u32;
                let mut rl = stream.launch_builder(&route_fn);
                rl.arg(&a_rlog)
                    .arg(&mut a_rids)
                    .arg(&mut a_rscores)
                    .arg(&one_u32);
                // SAFETY: valid 256-logit router output and top-8 buffers for 1 token.
                unsafe {
                    rl.launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                }
                let a_down = fp8_ops.routed_down_outputs(
                    &d_x, &a_rids, &a_rscores, &g_ptrs, &g_sptrs, &u_ptrs, &u_sptrs, &d_ptrs,
                    &d_sptrs, 1, 8, h, i,
                )?;
                aux.join(&stream)?;
                fp8_ops.expert_weighted_sum_merge(
                    &a_down, &a_rscores, &a_sh, &a_gt, &mut a_out, 1, 8, h,
                )?;
                Ok(())
            };

            // Warmup cuBLASLt plans eagerly, then capture + replay inside CuGraphExec.
            run_aux()?;
            stream.synchronize()?;
            CuGraphExec::capture(&stream, run_aux)?
        };
        assert_eq!(stream.clone_dtoh(&a_out)?, want);

        stream.memset_zeros(&mut a_out)?;
        exec.launch(&stream)?;
        stream.synchronize()?;
        assert_eq!(stream.clone_dtoh(&a_out)?, want);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_sparse_moe_prefill_with_aux_matches_sequential() -> Result<()> {
        use crate::exec::AuxBranch;
        use cudarc::driver::DevicePtr;
        use rllm_checkpoint::fp8::f32_to_fp8_e4m3_rne as fp8;

        let ctx = CudaContext::new(0)?;
        // SAFETY: test owns single main + aux stream synchronized explicitly.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let info = GpuDeviceInfo::probe(&ctx, 0)?;
        let module = ctx.load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            info.compute_capability,
        )?)?;
        let route_fn = module.load_function("route_256_8")?;
        let mut main_bf = Bf16Gemm::new(stream.clone())?;
        let fp8_ops = Fp8BlockGemm::new(&ctx, stream.clone())?;
        let mut aux = AuxBranch::new(&ctx)?;
        let (n, h, i) = (64usize, 256usize, 256usize);

        let router_w = stream.clone_htod(
            &(0..256 * h)
                .map(|k| bf(((k * 5 % 29) as f32 - 14.0) * 0.02))
                .collect::<Vec<_>>(),
        )?;
        let shared_gate = stream.clone_htod(
            &(0..i * h)
                .map(|k| bf(((k * 3 % 19) as f32 - 9.0) * 0.03))
                .collect::<Vec<_>>(),
        )?;
        let shared_up = stream.clone_htod(
            &(0..i * h)
                .map(|k| bf(((k * 7 % 23) as f32 - 11.0) * 0.03))
                .collect::<Vec<_>>(),
        )?;
        let shared_down = stream.clone_htod(
            &(0..h * i)
                .map(|k| bf(((k * 11 % 17) as f32 - 8.0) * 0.02))
                .collect::<Vec<_>>(),
        )?;
        let shared_logit = stream.clone_htod(
            &(0..h)
                .map(|k| bf(((k * 13 % 21) as f32 - 10.0) * 0.05))
                .collect::<Vec<_>>(),
        )?;

        type ExpertProj = (
            Vec<CudaSlice<u8>>,
            Vec<CudaSlice<f32>>,
            CudaSlice<u64>,
            CudaSlice<u64>,
        );
        let make_experts = |salt: usize| -> Result<ExpertProj> {
            let mut ws = Vec::with_capacity(256);
            let mut ss = Vec::with_capacity(256);
            let mut wp = Vec::with_capacity(256);
            let mut sp = Vec::with_capacity(256);
            for e in 0..256 {
                let w: Vec<u8> = (0..i * h)
                    .map(|k| fp8((((k + e * 7 + salt) % 19) as f32 - 9.0) * 0.125))
                    .collect();
                let sc: Vec<f32> = (0..(i / 128) * (h / 128))
                    .map(|k| 0.25 + ((k + e) % 3) as f32 * 0.125)
                    .collect();
                let wd = stream.clone_htod(&w)?;
                let sd = stream.clone_htod(&sc)?;
                wp.push(wd.device_ptr(&stream).0);
                sp.push(sd.device_ptr(&stream).0);
                ws.push(wd);
                ss.push(sd);
            }
            Ok((ws, ss, stream.clone_htod(&wp)?, stream.clone_htod(&sp)?))
        };
        let (_gw, _gs, g_ptrs, g_sptrs) = make_experts(2)?;
        let (_uw, _us, u_ptrs, u_sptrs) = make_experts(6)?;
        let (_dw, _ds, d_ptrs, d_sptrs) = make_experts(10)?;

        let x_h: Vec<u16> = (0..n * h)
            .map(|k| bf(((k * 9 % 25) as f32 - 12.0) * 0.1))
            .collect();
        let d_x = stream.clone_htod(&x_h)?;
        let mut x_fp8 = stream.alloc_zeros::<u8>(n * h)?;
        let mut act_scales = stream.alloc_zeros::<f32>(n * (h / 128))?;
        fp8_ops.quantize_activations(&d_x, &mut x_fp8, &mut act_scales, n, h)?;

        let mut ref_logits = stream.alloc_zeros::<u16>(n * 256)?;
        main_bf.matmul_with_reduction(
            &d_x,
            &router_w,
            &mut ref_logits,
            n,
            256,
            h,
            Reduction::LibraryDefault,
        )?;
        let ref_routing = select_top8(&stream, &route_fn, ref_logits.into())?;
        let ref_down = fp8_ops.routed_down_outputs_prequant(
            &x_fp8,
            &act_scales,
            &ref_routing.ids,
            &ref_routing.scores,
            &g_ptrs,
            &g_sptrs,
            &u_ptrs,
            &u_sptrs,
            &d_ptrs,
            &d_sptrs,
            n,
            8,
            h,
            i,
        )?;
        let mut r_sg = stream.alloc_zeros::<u16>(n * i)?;
        let mut r_su = stream.alloc_zeros::<u16>(n * i)?;
        let mut r_sm = stream.alloc_zeros::<u16>(n * i)?;
        let mut r_sh = stream.alloc_zeros::<u16>(n * h)?;
        let mut r_gt = stream.alloc_zeros::<u16>(n)?;
        main_bf.matmul_with_reduction(
            &d_x,
            &shared_gate,
            &mut r_sg,
            n,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        main_bf.matmul_with_reduction(
            &d_x,
            &shared_up,
            &mut r_su,
            n,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        fp8_ops.swiglu_separate(&r_sg, &r_su, &mut r_sm, n, i)?;
        main_bf.matmul_nt(&r_sm, &shared_down, &mut r_sh, n, h, i)?;
        main_bf.matmul_nt(&d_x, &shared_logit, &mut r_gt, n, 1, h)?;
        let mut ref_out = stream.alloc_zeros::<u16>(n * h)?;
        fp8_ops.expert_weighted_sum_merge(
            &ref_down,
            &ref_routing.scores,
            &r_sh,
            &r_gt,
            &mut ref_out,
            n,
            8,
            h,
        )?;
        stream.synchronize()?;
        let want = stream.clone_dtoh(&ref_out)?;

        let mut a_sg = stream.alloc_zeros::<u16>(n * i)?;
        let mut a_su = stream.alloc_zeros::<u16>(n * i)?;
        let mut a_sm = stream.alloc_zeros::<u16>(n * i)?;
        let mut a_sh = stream.alloc_zeros::<u16>(n * h)?;
        let mut a_gt = stream.alloc_zeros::<u16>(n)?;
        let mut a_rlog = stream.alloc_zeros::<u16>(n * 256)?;
        let mut a_out = stream.alloc_zeros::<u16>(n * h)?;

        aux.fork(&stream)?;
        aux.bf.matmul_with_reduction(
            &d_x,
            &shared_gate,
            &mut a_sg,
            n,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        aux.bf.matmul_with_reduction(
            &d_x,
            &shared_up,
            &mut a_su,
            n,
            i,
            h,
            Reduction::LibraryDefault,
        )?;
        fp8_ops.swiglu_separate_on(&aux.stream, &a_sg, &a_su, &mut a_sm, n, i)?;
        aux.bf.matmul_nt(&a_sm, &shared_down, &mut a_sh, n, h, i)?;
        aux.bf.matmul_nt(&d_x, &shared_logit, &mut a_gt, n, 1, h)?;

        main_bf.matmul_with_reduction(
            &d_x,
            &router_w,
            &mut a_rlog,
            n,
            256,
            h,
            Reduction::LibraryDefault,
        )?;
        let a_routing = select_top8(&stream, &route_fn, a_rlog.into())?;
        let a_down = fp8_ops.routed_down_outputs_prequant(
            &x_fp8,
            &act_scales,
            &a_routing.ids,
            &a_routing.scores,
            &g_ptrs,
            &g_sptrs,
            &u_ptrs,
            &u_sptrs,
            &d_ptrs,
            &d_sptrs,
            n,
            8,
            h,
            i,
        )?;
        aux.join(&stream)?;
        fp8_ops.expert_weighted_sum_merge(
            &a_down,
            &a_routing.scores,
            &a_sh,
            &a_gt,
            &mut a_out,
            n,
            8,
            h,
        )?;
        stream.synchronize()?;
        let got = stream.clone_dtoh(&a_out)?;
        let d = diff_bf16(&got, &want)?;
        assert!(
            d.rel_l2 <= 1e-4 && d.peak <= 1e-3,
            "prefill aux MoE diff={d:?}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_route_256_8_bit_exact() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let info = GpuDeviceInfo::probe(&ctx, 0)?;
        let module = ctx.load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            info.compute_capability,
        )?)?;
        let kernel = module.load_function("route_256_8")?;
        for n in [1usize, 7usize, 65usize] {
            let mut x = vec![0u16; n * 256];
            for tok in 0..n {
                for e in 0..256 {
                    // Mix unique logits and deterministic ties across lanes/warps.
                    let val = if (tok + e) % 19 == 0 {
                        3.5
                    } else if e % 32 == 5 && tok % 2 == 0 {
                        2.25
                    } else {
                        ((tok * 13 + e * 7) % 47) as f32 * 0.0625 - 1.5
                    };
                    x[tok * 256 + e] = bf(val);
                }
            }
            let r = select_top8(&stream, &kernel, stream.clone_htod(&x)?.into())?;
            let got_ids = stream.clone_dtoh(&r.ids)?;
            let got_scores = stream.clone_dtoh(&r.scores)?;

            let mut want_ids = Vec::with_capacity(n * 8);
            let mut want_scores = Vec::with_capacity(n * 8);
            for tok in 0..n {
                let mut pairs: Vec<(f32, usize)> = (0..256)
                    .map(|e| (bf16_to_f32(x[tok * 256 + e]), e))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let max_v = pairs[0].0;
                let mut exps = [0.0f32; 8];
                let mut sum = 0.0f32;
                for k in 0..8 {
                    want_ids.push(pairs[k].1 as i32);
                    exps[k] = (pairs[k].0 - max_v).exp();
                    sum += exps[k];
                }
                for &ex in &exps {
                    want_scores.push(bf(ex / sum));
                }
            }
            assert_eq!(got_ids, want_ids, "route_256_8 ids mismatch n={n}");
            let sc_diff = crate::replay::diff_bf16(&got_scores, &want_scores)?;
            assert!(
                sc_diff.peak <= 1e-3 && sc_diff.rel_l2 <= 1e-4,
                "route_256_8 scores mismatch n={n}: {sc_diff:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_residual_and_rms_warp32_matches_separate_bit_exact() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let info = GpuDeviceInfo::probe(&ctx, 0)?;
        let module = ctx.load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            info.compute_capability,
        )?)?;
        for name in [
            "residual_and_rms_warp32",
            "residual_and_rms_m1",
            "qwen_rms_warp32",
            "bf16_gemv_m1_r1",
            "bf16_gemv_m1_r2",
            "bf16_gemv_m1_r4",
        ] {
            let func = module.load_function(name)?;
            let local_bytes = func.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
            )?;
            assert_eq!(local_bytes, 0, "{name} spilled {local_bytes} bytes");
        }
        let res_rms_fn = module.load_function("residual_and_rms_warp32")?;
        let combine_fn = module.load_function("inject_residual")?;
        let text = TextOps::new(stream.clone())?;

        let (n, h, streams) = (7usize, 2048usize, 4usize);
        let width = h * streams;
        let x_h: Vec<u16> = (0..n * width)
            .map(|i| bf((((i * 17 + 3) % 41) as f32 - 20.0) * 0.05))
            .collect();
        let block_h: Vec<u16> = (0..n * h)
            .map(|i| bf((((i * 11 + 5) % 37) as f32 - 18.0) * 0.04))
            .collect();
        let w_inj_h: Vec<u16> = (0..n * streams)
            .map(|i| bf(0.25 + (i % 7) as f32 * 0.15))
            .collect();
        let norm_w_h: Vec<u16> = (0..width)
            .map(|i| bf((((i * 13 + 7) % 31) as f32 - 15.0) * 0.03))
            .collect();

        let d_x = stream.clone_htod(&x_h)?;
        let d_block = stream.clone_htod(&block_h)?;
        let d_w_inj = stream.clone_htod(&w_inj_h)?;
        let d_norm_w = stream.clone_htod(&norm_w_h)?;

        let count_u32 = (n * width) as u32;
        let h_u32 = h as u32;
        let s_u32 = streams as u32;
        let mut res_ref = stream.alloc_zeros::<u16>(n * width)?;
        let mut l_comb = stream.launch_builder(&combine_fn);
        l_comb
            .arg(&d_x)
            .arg(&d_block)
            .arg(&d_w_inj)
            .arg(&mut res_ref)
            .arg(&count_u32)
            .arg(&h_u32)
            .arg(&s_u32);
        // SAFETY: buffers match `[n, 4, 2048]`, `[n, 2048]`, `[n, 4]`.
        unsafe {
            l_comb.launch(LaunchConfig::for_num_elems(count_u32 / 8))?;
        }
        let norm_ref = text.rms_norm(&res_ref, &d_norm_w, h, 1e-6, None)?;

        let total_groups = (n * streams) as u32;
        let norm_width = width as u32;
        let eps = 1e-6f32;
        let mut res_fused = d_x.clone();
        let mut norm_fused = stream.alloc_zeros::<u16>(n * width)?;
        let mut l_fused = stream.launch_builder(&res_rms_fn);
        l_fused
            .arg(&mut res_fused)
            .arg(&d_block)
            .arg(&d_w_inj)
            .arg(&d_norm_w)
            .arg(&mut norm_fused)
            .arg(&total_groups)
            .arg(&norm_width)
            .arg(&eps);
        // SAFETY: `[n, 4, 2048]` groups with 8 warps/CTA.
        unsafe {
            l_fused.launch(LaunchConfig {
                grid_dim: (total_groups.div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }

        assert_eq!(stream.clone_dtoh(&res_fused)?, stream.clone_dtoh(&res_ref)?);
        assert_eq!(
            stream.clone_dtoh(&norm_fused)?,
            stream.clone_dtoh(&norm_ref)?
        );

        // Verify the M=1 kernel `residual_and_rms_m1` against separate `inject_residual` + `qwen_rms`.
        let res_rms_m1_fn = module.load_function("residual_and_rms_m1")?;
        let x1_h: Vec<u16> = (0..width)
            .map(|i| bf((((i * 19 + 5) % 41) as f32 - 20.0) * 0.05))
            .collect();
        let blk1_h: Vec<u16> = (0..h)
            .map(|i| bf((((i * 13 + 7) % 37) as f32 - 18.0) * 0.04))
            .collect();
        let inj1_h: Vec<u16> = (0..4).map(|i| bf(0.3 + i as f32 * 0.2)).collect();
        let x1_d = stream.clone_htod(&x1_h)?;
        let blk1_d = stream.clone_htod(&blk1_h)?;
        let inj1_d = stream.clone_htod(&inj1_h)?;
        let nw1_d = stream.clone_htod(&norm_w_h)?;
        let mut x1_mut = x1_d.clone();
        let mut norm1_out = stream.alloc_zeros::<u16>(width)?;
        let mut lm1 = stream.launch_builder(&res_rms_m1_fn);
        lm1.arg(&mut x1_mut)
            .arg(&blk1_d)
            .arg(&inj1_d)
            .arg(&nw1_d)
            .arg(&mut norm1_out)
            .arg(&norm_width)
            .arg(&eps);
        // SAFETY: `grid = (4, 1, 1), block = (128, 1, 1)` matches `H=2048, streams=4`.
        unsafe {
            lm1.launch(LaunchConfig {
                grid_dim: (4, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let w_u32_1 = width as u32;
        let mut res1_ref = stream.alloc_zeros::<u16>(width)?;
        let mut lc1 = stream.launch_builder(&combine_fn);
        lc1.arg(&x1_d)
            .arg(&blk1_d)
            .arg(&inj1_d)
            .arg(&mut res1_ref)
            .arg(&w_u32_1)
            .arg(&h_u32)
            .arg(&s_u32);
        // SAFETY: buffers match `[1, 4, 2048]`, `[1, 2048]`, `[1, 4]`.
        unsafe {
            lc1.launch(LaunchConfig::for_num_elems(w_u32_1 / 8))?;
        }
        assert_eq!(stream.clone_dtoh(&x1_mut)?, stream.clone_dtoh(&res1_ref)?);
        let norm1_ref = text.rms_norm(&res1_ref, &nw1_d, h, 1e-6, None)?;
        assert_eq!(
            stream.clone_dtoh(&norm1_out)?,
            stream.clone_dtoh(&norm1_ref)?
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_mix_mean_inject_and_quant_matches_separate_bit_exact() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let info = GpuDeviceInfo::probe(&ctx, 0)?;
        let module = ctx.load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            info.compute_capability,
        )?)?;
        let fused_fn = module.load_function("mix_mean_inject_and_quant_fp8")?;
        let local_bytes = fused_fn.get_attribute(
            cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        )?;
        assert_eq!(
            local_bytes, 0,
            "mix_mean_inject_and_quant_fp8 spilled {local_bytes} bytes"
        );
        let sep_mix = module.load_function("mix_mean_and_inject")?;
        let fp8 = Fp8BlockGemm::new(&ctx, stream.clone())?;

        for n in [1usize, 7usize] {
            let x_h: Vec<u16> = (0..n * 4 * 2048)
                .map(|i| bf((((i * 19 + 5) % 43) as f32 - 21.0) * 0.05))
                .collect();
            let logits_h: Vec<u16> = (0..n * 4 * 2048)
                .map(|i| bf((((i * 11 + 3) % 37) as f32 - 18.0) * 0.04))
                .collect();
            let inj_h: Vec<u16> = (0..n * 4)
                .map(|i| bf(((i * 7 % 17) as f32 - 8.0) * 0.25))
                .collect();

            let d_x = stream.clone_htod(&x_h)?;
            let d_logits = stream.clone_htod(&logits_h)?;
            let mut d_inj_ref = stream.clone_htod(&inj_h)?;
            let mut d_inj_fused = stream.clone_htod(&inj_h)?;

            let mut d_y_ref = stream.alloc_zeros::<u16>(n * 2048)?;
            let (h_u32, s_u32, mix_count, inj_count) =
                (2048u32, 4u32, (n * 2048) as u32, (n * 4) as u32);
            let mut l_sep = stream.launch_builder(&sep_mix);
            l_sep
                .arg(&d_x)
                .arg(&d_logits)
                .arg(&mut d_y_ref)
                .arg(&mut d_inj_ref)
                .arg(&h_u32)
                .arg(&s_u32)
                .arg(&mix_count)
                .arg(&inj_count);
            let sep_elems = ((n * 2048) / 8).max(n * 4) as u32;
            // SAFETY: buffers match `[n, 4, 2048]`, `[n, 2048]`, and `[n, 4]`.
            unsafe {
                l_sep.launch(LaunchConfig::for_num_elems(sep_elems))?;
            }
            let mut d_fp8_ref = stream.alloc_zeros::<u8>(n * 2048)?;
            let mut d_sc_ref = stream.alloc_zeros::<f32>(n * 16)?;
            fp8.quantize_activations(&d_y_ref, &mut d_fp8_ref, &mut d_sc_ref, n, 2048)?;

            let n_u32 = n as u32;
            let mut d_y_fused = stream.alloc_zeros::<u16>(n * 2048)?;
            let mut d_fp8_fused = stream.alloc_zeros::<u8>(n * 2048)?;
            let mut d_sc_fused = stream.alloc_zeros::<f32>(n * 16)?;
            let mut l_fused = stream.launch_builder(&fused_fn);
            l_fused
                .arg(&d_x)
                .arg(&d_logits)
                .arg(&mut d_y_fused)
                .arg(&mut d_inj_fused)
                .arg(&mut d_fp8_fused)
                .arg(&mut d_sc_fused)
                .arg(&n_u32);
            // SAFETY: `grid_dim = (2 * n, 1, 1), block_dim = (256, 1, 1)` covers all `16 * n` FP8 blocks and `4 * n` injections.
            unsafe {
                l_fused.launch(LaunchConfig {
                    grid_dim: (n_u32 * 2, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }

            assert_eq!(stream.clone_dtoh(&d_y_fused)?, stream.clone_dtoh(&d_y_ref)?);
            assert_eq!(
                stream.clone_dtoh(&d_inj_fused)?,
                stream.clone_dtoh(&d_inj_ref)?
            );
            assert_eq!(
                stream.clone_dtoh(&d_fp8_fused)?,
                stream.clone_dtoh(&d_fp8_ref)?
            );
            assert_eq!(
                stream.clone_dtoh(&d_sc_fused)?,
                stream.clone_dtoh(&d_sc_ref)?
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_rows_of_a_step_match_single_rows() -> Result<()> {
        use crate::{exec::AuxBranch, step::testing::noise};
        const W: usize = 8192;
        let ctx = CudaContext::new(0)?;
        // SAFETY: the two streams are synchronized by explicit events.
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
        );
        let config = rllm_checkpoint::qwen4::Config::parse(&fs::read(path)?)?;
        let mut t = config.text_config;
        t.rms_norm_eps = Some(1e-6);
        let mut ops = DecoderOps::new(s.clone(), &t)?;
        let mut aux = AuxBranch::new(&ctx)?;
        const H: usize = 2048;
        let pool = testing::ExpertBytes::new(&s, &t)?;
        let layer = testing::layer(&s, &t, &pool, 0)?;
        // No further from sums in f64 than cuBLASLt, which the mixers of a prompt use.
        let x = noise(&s, 4 * W, 39)?;
        let host = |x: &Buffer| -> Result<Vec<f64>> {
            Ok(s.clone_dtoh(x)?
                .iter()
                .map(|&v| bf16_to_f32(v).into())
                .collect())
        };
        let round = |v: f64| f64::from(bf16_to_f32(bf(v as f32)));
        let times = |x: &[f64], w: &Buffer, k: usize| -> Result<Vec<f64>> {
            let w = host(w)?;
            let dot = |x: &[f64], w: &[f64]| round(x.iter().zip(w).map(|(x, w)| x * w).sum());
            Ok(x.chunks(k)
                .flat_map(|x| w.chunks(k).map(move |w| dot(x, w)))
                .collect())
        };
        let w = &layer.attn;
        let norm = host(&*ops.text.rms_norm(&x, &w.norm, H, ops.eps, None)?)?;
        let inject = times(&norm, &w.inject, W)?;
        let inject: Vec<u16> = inject
            .iter()
            .map(|&v| bf((2. / (1. + (-round(v / 4.)).exp())) as f32))
            .collect();
        let low: Vec<f64> = times(&norm, &w.down, W)?
            .iter()
            .map(|&v| round(v / 4.))
            .map(|v| round(v / (1. + (-v).exp())))
            .collect();
        let logits = times(&low, &w.up, 256)?;
        let mixed: Vec<u16> = (0..4 * H)
            .map(|i| {
                let parts = (0..4).map(|stream| {
                    let j = i / H * W + stream * H + i % H;
                    round(round(1. / (1. + (-logits[j]).exp())) * norm[j])
                });
                bf((parts.sum::<f64>() / 4.) as f32)
            })
            .collect();
        let (a, b) = (ops.hyper_rows(&x, w, &mut aux)?, ops.hyper(&x, w)?);
        for (rows, batch, want) in [
            (&a.mixed, &b.mixed, &mixed),
            (&a.injection, &b.injection, &inject),
        ] {
            let off = |x: &Buffer| crate::replay::diff_bf16(&s.clone_dtoh(x)?, want);
            let (rows, batch) = (off(rows)?.rel_l2, off(batch)?.rel_l2);
            println!("error of rows {rows:e}, of cuBLASLt {batch:e}");
            assert!(rows <= batch.max(1e-3) * 1.1);
        }
        // What a decode step does around one attention block.
        let mut run = |x: &Buffer, block: &Buffer| -> Result<[Vec<u16>; 6]> {
            let mut x2 = s.alloc_zeros::<u16>(x.len())?;
            s.memcpy_dtod(x, &mut x2)?;
            let a = ops.hyper_rows(&x2, &layer.attn, &mut aux)?;
            let m = ops.residual_and_hyper_prequant_rows(
                &mut x2,
                block,
                &a.injection,
                &layer.mlp,
                &mut aux,
            )?;
            let moe = ops.sparse_moe_rows(&m, &layer, &mut aux)?;
            let next =
                ops.residual_and_hyper_rows(&mut x2, &moe, &m.injection, &layer.attn, &mut aux)?;
            Ok([
                s.clone_dtoh(&*a.mixed)?,
                s.clone_dtoh(&*m.mixed)?,
                s.clone_dtoh(&*moe)?,
                s.clone_dtoh(&x2)?,
                s.clone_dtoh(&*next.mixed)?,
                s.clone_dtoh(&*next.injection)?,
            ])
        };
        for n in [2, 3, 16] {
            let (x, block) = (noise(&s, n * W, 40)?, noise(&s, n * H, 41)?);
            let all = run(&x, &block)?;
            for row in 0..n {
                let mut x1 = s.alloc_zeros::<u16>(W)?;
                s.memcpy_dtod(&x.slice(row * W..(row + 1) * W), &mut x1)?;
                let mut b1 = s.alloc_zeros::<u16>(H)?;
                s.memcpy_dtod(&block.slice(row * H..(row + 1) * H), &mut b1)?;
                for (part, (all, one)) in all.iter().zip(run(&x1, &b1)?).enumerate() {
                    assert!(one.iter().all(|v| v & 0x7f80 != 0x7f80), "part {part}");
                    assert!(one.iter().any(|v| v & 0x7fff != 0), "part {part}");
                    let width = one.len();
                    assert!(
                        all[row * width..][..width] == one,
                        "part {part} of row {row} in {n}"
                    );
                }
            }
        }
        ctx.check_err()?;
        Ok(())
    }
}
