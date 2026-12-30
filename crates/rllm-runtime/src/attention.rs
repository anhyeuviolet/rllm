//! Batch-one Qwen4 attention with per-layer CUDA state across prefill and decode.
use crate::workspace::{self, Scratch};
use crate::{
    Result, RuntimeError,
    first_token::{Metrics, TextOps, exact, rows},
    gemm::{Bf16Gemm, Reduction},
    kernels::RUNTIME_CUDA_SRC,
    kv::{self, PagedKv, SessionPages},
    kv_format::{BF16, KvFormat},
    replay::{BlockLimit, DiffMetrics, RunReport, ToleranceFile, diff_bf16, diff_f32},
    replay_images::ReplayOptions,
    step::{Regime, SCALAR_GROUPS, Step},
    weights::{Weight, Weights},
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig,
    PushKernelArg,
};
use rllm_checkpoint::{
    fp8::f32_to_bf16_rne,
    manifest::{Identity, Manifest},
    qwen4::{LayerType, TextConfig},
    safetensors::{SavedDtype, SavedTensors},
};
use rllm_cuda::{GpuDeviceInfo, compile_cuda_source};
use std::{collections::BTreeMap, fs, path::Path, rc::Rc, sync::Arc};

use format_replay::FormatReplay;
pub(crate) use format_replay::{Session, Twins};

type Buf = CudaSlice<u16>;
const H: usize = 2048;
const CONV: usize = 8192 * 4;
const STATE: usize = 32 * 128 * 128;
const MAX_POS: usize = crate::model::MAX_POSITIONS;
fn invalid(s: &str) -> RuntimeError {
    RuntimeError::Invalid(s.into())
}

pub struct DeltaWeights {
    qkv: Weight<u16>,
    z: Weight<u16>,
    a: Weight<u16>,
    b: Weight<u16>,
    conv: Weight<u16>,
    log_a: Weight<u16>,
    bias: Weight<u16>,
    norm: Weight<u16>,
    out: Weight<u16>,
}
pub struct QsaWeights {
    q: Weight<u16>,
    k: Weight<u16>,
    v: Weight<u16>,
    o: Weight<u16>,
    qn: Weight<u16>,
    kn: Weight<u16>,
    index: Weight<u16>,
    iqn: Weight<u16>,
    ikn: Weight<u16>,
}
pub enum AttentionWeights {
    Delta(DeltaWeights),
    Qsa(QsaWeights),
}

/// Reads the BF16 tensors of one attention block below `prefix`, each of so many elements.
fn reader<'a>(
    pool: &'a Weights,
    prefix: String,
) -> impl Fn(&str, usize) -> Result<Weight<u16>> + 'a {
    move |key, len| {
        let name = format!("{prefix}.{key}");
        let v = pool.bf16(&name)?;
        if v.len() != len {
            return Err(invalid(&format!("invalid BF16 tensor {name}")));
        }
        Ok(v)
    }
}

impl QsaWeights {
    /// Of attention layer `layer` below `root`, which is `mtp` for the MTP layer.
    pub(crate) fn load_prefix(pool: &Weights, layer: usize, root: &str) -> Result<Self> {
        let read = reader(pool, format!("{root}.layers.{layer}.self_attn"));
        let weight = |key: &str, len| read(&format!("{key}.weight"), len);
        Ok(Self {
            q: weight("q_proj", 8192 * H)?,
            k: weight("k_proj", 512 * H)?,
            v: weight("v_proj", 512 * H)?,
            o: weight("o_proj", 4096 * H)?,
            qn: weight("q_norm", 256)?,
            kn: weight("k_norm", 256)?,
            index: weight("indexer.index_qk_proj", 640 * H)?,
            iqn: weight("indexer.q_layernorm", 128)?,
            ikn: weight("indexer.k_layernorm", 128)?,
        })
    }
}

impl AttentionWeights {
    pub fn load(pool: &Weights, layer: usize) -> Result<Self> {
        const ROOT: &str = "model.language_model";
        let manifest = &pool.loaded().manifest;
        let kind = manifest
            .config
            .text_config
            .layer_types
            .get(layer)
            .ok_or_else(|| invalid("unknown layer"))?;
        Ok(match kind {
            LayerType::LinearAttention => {
                let read = reader(pool, format!("{ROOT}.layers.{layer}.linear_attn"));
                let weight = |key: &str, len| read(&format!("{key}.weight"), len);
                Self::Delta(DeltaWeights {
                    qkv: weight("in_proj_qkv", 8192 * H)?,
                    z: weight("in_proj_z", 4096 * H)?,
                    a: weight("in_proj_a", 32 * H)?,
                    b: weight("in_proj_b", 32 * H)?,
                    conv: weight("conv1d", CONV)?,
                    log_a: read("A_log", 32)?,
                    bias: read("dt_bias", 32)?,
                    norm: weight("norm", 128)?,
                    out: weight("out_proj", 4096 * H)?,
                })
            }
            LayerType::FullAttention => Self::Qsa(QsaWeights::load_prefix(pool, layer, ROOT)?),
        })
    }
}

pub struct DeltaCache {
    pub(crate) conv: Scratch<u16>,
    pub(crate) state: Scratch<f32>,
}
/// Words of the index rows of a group that is not full yet.
pub(crate) const TAIL_WORDS: usize = 1024;

pub struct QsaCache {
    pub(crate) format: &'static KvFormat,
    /// The bytes of the format, two in every element. Numbers only in BF16.
    pub(crate) keys: Scratch<u16>,
    pub(crate) values: Scratch<u16>,
    /// What lies beside the blocks of both, if the format has such an array.
    pub(crate) beside: Option<Scratch<u16>>,
    pub(crate) compressed: Scratch<u16>,
    pub(crate) tail: Scratch<u16>,
    pub(crate) past: usize,
    pub(crate) capacity: usize,
}
impl DeltaCache {
    pub(crate) fn pointers(&self, stream: &CudaStream) -> [u64; 2] {
        use cudarc::driver::DevicePtr;
        [
            self.conv.device_ptr(stream).0,
            self.state.device_ptr(stream).0,
        ]
    }
    pub(crate) fn digest(&self, stream: &Arc<CudaStream>, into: &mut sha2::Sha256) -> Result<()> {
        kv::digest(stream, &self.conv, into)?;
        kv::digest(stream, &self.state, into)
    }
}

/// Words that a token takes among the keys or the values, and beside both of them.
pub(crate) fn token_words(format: &KvFormat) -> (usize, usize) {
    (format.block_bytes, 2 * format.beside_bytes)
}

impl QsaCache {
    pub fn past(&self) -> usize {
        self.past
    }

    pub(crate) fn pointers(&self, stream: &CudaStream) -> [u64; 4] {
        use cudarc::driver::DevicePtr;
        [&self.keys, &self.values, &self.compressed, &self.tail].map(|s| s.device_ptr(stream).0)
    }
    /// Everything written so far, and nothing else.
    pub(crate) fn digest(&self, stream: &Arc<CudaStream>, into: &mut sha2::Sha256) -> Result<()> {
        let (n, groups) = (self.past, self.past.div_ceil(4));
        let (words, beside) = token_words(self.format);
        kv::digest(stream, &self.keys.slice(..n * words), into)?;
        kv::digest(stream, &self.values.slice(..n * words), into)?;
        if let Some(array) = &self.beside {
            kv::digest(stream, &array.slice(..n * beside), into)?;
        }
        kv::digest(stream, &self.compressed.slice(..groups * 128), into)?;
        kv::digest(stream, &self.tail, into)
    }
    /// The bytes of the keys, or of the values, of the first `n` tokens, and those beside them.
    pub(crate) fn stored(
        &self,
        stream: &Arc<CudaStream>,
        array: usize,
        n: usize,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let (words, beside) = token_words(self.format);
        let of = [&self.keys, &self.values][array];
        let data = kv::bytes(stream, &of.slice(..n * words))?;
        let Some(both) = &self.beside else {
            return Ok((data, Vec::new()));
        };
        let both = kv::bytes(stream, &both.slice(..n * beside))?;
        // Keys and values take turns.
        let turns = both.chunks_exact(self.format.beside_bytes);
        let own = turns.skip(array).step_by(2).flatten().copied().collect();
        Ok((data, own))
    }
    /// The keys, or the values, of the first `n` tokens as a read gives them.
    pub(crate) fn read(
        &self,
        stream: &Arc<CudaStream>,
        array: usize,
        n: usize,
    ) -> Result<Vec<u16>> {
        let (data, beside) = self.stored(stream, array, n)?;
        Ok(self.format.decode_all(&data, &beside))
    }
}

pub struct DeviceRope {
    buf: Scratch<u16>,
    half: usize,
    past: usize,
    len: usize,
}

pub(crate) struct RopeViews<'a> {
    pub(crate) cos: cudarc::driver::CudaView<'a, u16>,
    pub(crate) sin: cudarc::driver::CudaView<'a, u16>,
    pub(crate) past: usize,
    pub(crate) len: usize,
}

impl DeviceRope {
    /// The tables as the kernels read them: all cos, then all sin.
    pub(crate) fn read(&self, stream: &Arc<CudaStream>) -> Result<(Vec<u16>, Vec<u16>)> {
        let mut cos = stream.clone_dtoh(&*self.buf)?;
        let sin = cos.split_off(self.half);
        Ok((cos, sin))
    }
}

type Between = Box<dyn FnMut() -> Result<()>>;

pub struct AttentionOps {
    stream: Arc<CudaStream>,
    delta_conv: CudaFunction,
    delta_conv_parallel: CudaFunction,
    delta_conv_save_history: CudaFunction,
    delta_conv_and_prep_qk: CudaFunction,
    delta_prep: CudaFunction,
    delta_step_one: CudaFunction,
    delta_step_one_fast: CudaFunction,
    delta_scan_prepped: CudaFunction,
    delta_wy_phase1: CudaFunction,
    delta_wy_phase2: CudaFunction,
    qsa_prep_fused: CudaFunction,
    qsa_prep_prefill: CudaFunction,
    pack_index: CudaFunction,
    group_index: CudaFunction,
    index_rope: CudaFunction,
    qsa_index_fused: CudaFunction,
    qsa_index_chunk_fused: CudaFunction,
    select_groups_short: CudaFunction,
    score_qsa_groups: CudaFunction,
    score_qsa_groups_mma: CudaFunction,
    select_groups_from_scores: CudaFunction,
    sparse_attention: CudaFunction,
    sparse_attention_gqa: CudaFunction,
    sparse_attention_gqa_mma: CudaFunction,
    sparse_attention_gqa_split: CudaFunction,
    sparse_attention_gqa_reduce: CudaFunction,
    delta_conv_rows: CudaFunction,
    delta_step_rows: CudaFunction,
    qsa_prep_rows: CudaFunction,
    qsa_index_rows: CudaFunction,
    select_short_rows: CudaFunction,
    score_rows_fn: CudaFunction,
    score_rows_mma: CudaFunction,
    select_slices: CudaFunction,
    merge_slices: CudaFunction,
    select_rows_fn: CudaFunction,
    select_merged_rows: CudaFunction,
    sparse_attention_rows: CudaFunction,
    sparse_attention_split_rows: CudaFunction,
    sparse_attention_reduce_rows: CudaFunction,
    window: Option<WindowDeltaOps>,
    window_qsa: Option<WindowQsa>,
    gemm: Bf16Gemm,
    text: TextOps,
    has_bf16_mma: bool,
    eps: f32,
    pub(crate) theta: f32,
    budget: usize,
    format: &'static KvFormat,
    /// See [`kv::beside`]. A constant of the kernels.
    beside: u64,
    /// Runs after the new keys and values are written and before anything reads them. No kernel
    /// of a service has it.
    #[cfg(any(test, feature = "testing"))]
    between: Option<Between>,
    /// Rows of a prompt that are scored at a time, in place of [`score_tile`].
    #[cfg(test)]
    tile: Option<usize>,
}

// Launch only the statically named kernels in attention.cu. Their grid and
// buffer sizes follow the checkpoint dimensions checked at construction.
macro_rules! launch {
    ($stream:expr, $fun:expr, $x:expr, $y:expr, $threads:expr, $($arg:expr),+) => {{
        let mut call = $stream.launch_builder($fun);
        $(call.arg($arg);)+
        let config = LaunchConfig {
            grid_dim: ($x as u32, $y as u32, 1),
            block_dim: ($threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: callers pass the exact scalar types and contiguous buffers
        // required by the named CUDA function for this grid and block size.
        unsafe { call.launch(config)?; }
    }};
}

pub(crate) mod mtp;
pub(crate) mod mtp_replay;
mod mtp_round;
mod window_delta;
pub(crate) use window_delta::{DELTA_JOURNAL_FLOATS_PER_ROW, WindowDeltaOps};
mod window_qsa;
pub(crate) use window_qsa::JOURNAL_WORDS;
use window_qsa::WindowQsa;

/// The kernels for keys and values in one format, `beside` bytes from the keys of a layer to what
/// lies beside its blocks.
fn attention_module(
    ctx: &Arc<CudaContext>,
    format: &KvFormat,
    beside: u64,
) -> Result<Arc<CudaModule>> {
    compile_attention(ctx, format, beside, "")
}

fn window_delta_module(
    ctx: &Arc<CudaContext>,
    format: &KvFormat,
    beside: u64,
) -> Result<Arc<CudaModule>> {
    compile_attention(
        ctx,
        format,
        beside,
        include_str!("attention/window_delta.cu"),
    )
}

/// As `attention_module`, with `more` kernels after the others.
fn compile_attention(
    ctx: &Arc<CudaContext>,
    format: &KvFormat,
    beside: u64,
    more: &str,
) -> Result<Arc<CudaModule>> {
    let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
    let src = format!(
        "#define {} 1\n#define KV_BESIDE {beside}ull\n{RUNTIME_CUDA_SRC}\n{}\n{}\n{more}",
        format.define,
        include_str!("kv_format.cu"),
        include_str!("attention.cu"),
    );
    Ok(ctx.load_module(compile_cuda_source(&src, info.compute_capability)?)?)
}

fn window_qsa_module(
    ctx: &Arc<CudaContext>,
    format: &KvFormat,
    beside: u64,
) -> Result<Arc<CudaModule>> {
    compile_attention(ctx, format, beside, include_str!("attention/window_qsa.cu"))
}

/// The axis of position (T, H, W) that frequency `i` of 32 turns by: the interleaved sections 11,
/// 11, 10 of `mrope_section` in `config.json`. Of the reference, `recomposition_frequencies`: H
/// takes `1, 4, .. < 33`, W takes `2, 5, .. < 30`, T the rest.
const fn rotary_axis(i: usize) -> usize {
    match i % 3 {
        1 if i < 3 * 11 => 1,
        2 if i < 3 * 10 => 2,
        _ => 0,
    }
}

/// BF16 cos and sin of each position (T, H, W), in rows of 64: 32 frequencies, twice. With the
/// three numbers equal these are the tables of the text alone, bit for bit.
fn for_each_rotary(
    positions: impl IntoIterator<Item = [usize; 3]>,
    theta: f32,
    mut write_pair: impl FnMut(usize, u16, u16),
) {
    let freq: [f32; 32] = std::array::from_fn(|i| 1. / theta.powf(i as f32 / 32.));
    for (idx, at) in positions.into_iter().enumerate() {
        let base = idx * 64;
        for rep in 0..2 {
            let row = base + rep * 32;
            for (i, &inv) in freq.iter().enumerate() {
                let pos = at[rotary_axis(i)];
                let (s, c) = (pos as f32 * inv).sin_cos();
                write_pair(row + i, f32_to_bf16_rne(c), f32_to_bf16_rne(s));
            }
        }
    }
}

/// The positions of text alone: each its index, on all three axes.
fn text_positions(start: usize, n: usize) -> impl Iterator<Item = [usize; 3]> {
    (start..start + n).map(|p| [p; 3])
}

pub(crate) fn rotary(start: usize, n: usize, theta: f32) -> (Vec<u16>, Vec<u16>) {
    rotary_of(text_positions(start, n), n, theta)
}

/// As [`rotary`], at the positions (T, H, W) of [`crate::prompt_image::position`].
pub(crate) fn rotary_at(at: &[[usize; 3]], theta: f32) -> (Vec<u16>, Vec<u16>) {
    rotary_of(at.iter().copied(), at.len(), theta)
}

/// [`AttentionOps::fill_rope_host_bytes_at`].
fn fill_rope_bytes(at: &[[usize; 3]], theta: f32, dst: &mut [u8]) {
    let n = at.len();
    let half_bytes = n * 64 * size_of::<u16>();
    let (cos_bytes, sin_bytes) = dst[..half_bytes * 2].split_at_mut(half_bytes);
    for_each_rotary(at.iter().copied(), theta, |i, c, s| {
        let off = i * size_of::<u16>();
        cos_bytes[off..off + 2].copy_from_slice(&c.to_ne_bytes());
        sin_bytes[off..off + 2].copy_from_slice(&s.to_ne_bytes());
    });
}

fn rotary_of(
    positions: impl IntoIterator<Item = [usize; 3]>,
    n: usize,
    theta: f32,
) -> (Vec<u16>, Vec<u16>) {
    let mut cos = vec![0u16; n * 64];
    let mut sin = vec![0u16; n * 64];
    for_each_rotary(positions, theta, |i, c, s| {
        cos[i] = c;
        sin[i] = s;
    });
    (cos, sin)
}

impl AttentionOps {
    /// For keys and values in BF16, in pages or not.
    pub fn new(stream: Arc<CudaStream>, t: &TextConfig) -> Result<Self> {
        Self::with_kv(stream, t, &BF16, 0)
    }
    /// For keys and values in `format`, where [`kv::beside`] of their layout is `beside`.
    pub fn with_kv(
        stream: Arc<CudaStream>,
        t: &TextConfig,
        format: &'static KvFormat,
        beside: u64,
    ) -> Result<Self> {
        if [
            t.hidden_size,
            t.linear_conv_kernel_dim,
            t.linear_num_key_heads,
            t.linear_num_value_heads,
            t.linear_key_head_dim,
            t.linear_value_head_dim,
            t.num_attention_heads,
            t.num_key_value_heads,
            t.head_dim,
            t.indexer_n_heads,
            t.indexer_kv_heads,
            t.indexer_head_dim,
            t.indexer_compress_ratio,
        ] != [2048, 4, 16, 32, 128, 128, 16, 2, 256, 4, 1, 128, 4]
            || t.rope_parameters.partial_rotary_factor != 0.25
            || t.output_gate_type.as_deref() != Some("sigmoid")
            || t.hidden_act.as_deref() != Some("silu")
        {
            return Err(invalid("unsupported Qwen4 attention configuration"));
        }
        // MAX_POS is the runtime cap, and no more than the model's native context length.
        let channels = 2 * t.linear_num_key_heads * t.linear_key_head_dim
            + t.linear_num_value_heads * t.linear_value_head_dim;
        if t.hidden_size != H as u64
            || channels * t.linear_conv_kernel_dim != CONV as u64
            || t.linear_num_value_heads * t.linear_key_head_dim * t.linear_value_head_dim
                != STATE as u64
            || t.max_position_embeddings != 1_048_576
            || t.max_position_embeddings < MAX_POS as u64
        {
            return Err(invalid(
                "Qwen4 attention dimensions or position limit changed",
            ));
        }
        let budget = t
            .indexer_budget
            .filter(|v| *v > 0 && *v <= 2048 && v.is_multiple_of(4))
            .ok_or_else(|| invalid("invalid QSA budget"))?;
        let theta = t
            .rope_parameters
            .rope_theta
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or_else(|| invalid("invalid rope_theta"))?;
        let eps = t.rms_norm_eps.ok_or_else(|| invalid("missing epsilon"))?;
        let ctx = stream.context();
        let has_bf16_mma = GpuDeviceInfo::probe(ctx, ctx.ordinal())?
            .compute_capability
            .0
            >= 8;
        let module = attention_module(ctx, format, beside)?;
        Ok(Self {
            delta_conv: module.load_function("delta_conv")?,
            delta_conv_parallel: module.load_function("delta_conv_parallel")?,
            delta_conv_save_history: module.load_function("delta_conv_save_history")?,
            delta_conv_and_prep_qk: module.load_function("delta_conv_and_prep_qk")?,
            delta_prep: module.load_function("delta_prep")?,
            delta_step_one: module.load_function("delta_step_one")?,
            delta_step_one_fast: module.load_function("delta_step_one_fast")?,
            delta_scan_prepped: module.load_function("delta_scan_prepped")?,
            delta_wy_phase1: module.load_function("delta_wy_phase1_fp32")?,
            delta_wy_phase2: module.load_function("delta_wy_phase2_fp32")?,
            qsa_prep_fused: module.load_function("qsa_prep_fused")?,
            qsa_prep_prefill: module.load_function("qsa_prep_prefill")?,
            pack_index: module.load_function("pack_index")?,
            group_index: module.load_function("group_index")?,
            index_rope: module.load_function("index_rope")?,
            qsa_index_fused: module.load_function("qsa_index_fused")?,
            qsa_index_chunk_fused: module.load_function("qsa_index_chunk_fused")?,
            select_groups_short: module.load_function("select_groups_short")?,
            score_qsa_groups: module.load_function("score_qsa_groups")?,
            score_qsa_groups_mma: module.load_function("score_qsa_groups_mma")?,
            select_groups_from_scores: module.load_function("select_groups_from_scores")?,
            sparse_attention: module.load_function("sparse_attention")?,
            sparse_attention_gqa: module.load_function("sparse_attention_gqa")?,
            sparse_attention_gqa_mma: module.load_function("sparse_attention_gqa_mma")?,
            sparse_attention_gqa_split: module.load_function("sparse_attention_gqa_split")?,
            sparse_attention_gqa_reduce: module.load_function("sparse_attention_gqa_reduce")?,
            delta_conv_rows: module.load_function("delta_conv_rows")?,
            delta_step_rows: module.load_function("delta_step_rows")?,
            qsa_prep_rows: module.load_function("qsa_prep_rows")?,
            qsa_index_rows: module.load_function("qsa_index_rows")?,
            select_short_rows: module.load_function("select_short_rows")?,
            score_rows_fn: module.load_function("score_rows")?,
            score_rows_mma: module.load_function("score_rows_mma")?,
            select_slices: module.load_function("select_slices")?,
            merge_slices: module.load_function("merge_slices")?,
            select_rows_fn: module.load_function("select_rows")?,
            select_merged_rows: module.load_function("select_merged_rows")?,
            sparse_attention_rows: module.load_function("sparse_attention_rows")?,
            sparse_attention_split_rows: module.load_function("sparse_attention_split_rows")?,
            sparse_attention_reduce_rows: module.load_function("sparse_attention_reduce_rows")?,
            window: None,
            window_qsa: None,
            gemm: Bf16Gemm::new(stream.clone())?,
            text: TextOps::new(stream.clone())?,
            stream,
            has_bf16_mma,
            eps,
            theta,
            budget,
            format,
            beside,
            #[cfg(any(test, feature = "testing"))]
            between: None,
            #[cfg(test)]
            tile: None,
        })
    }

    fn window_delta(&mut self) -> Result<WindowDeltaOps> {
        if self.window.is_none() {
            let module = window_delta_module(self.stream.context(), self.format, self.beside)?;
            self.window = Some(WindowDeltaOps::new(&module)?);
        }
        Ok(self
            .window
            .as_ref()
            .expect("window module initialized")
            .clone())
    }
    #[cfg(any(test, feature = "testing"))]
    fn set_between(&mut self, between: Between) -> Result<()> {
        self.between = Some(between);
        Ok(())
    }
    #[cfg(not(any(test, feature = "testing")))]
    fn set_between(&mut self, _: Between) -> Result<()> {
        Err(invalid(
            "another KV format than BF16 is replayed by a build with the feature `testing` only",
        ))
    }
    pub fn delta_cache(&self) -> Result<DeltaCache> {
        Ok(DeltaCache {
            conv: workspace::state(&self.stream, CONV)?,
            state: workspace::state(&self.stream, STATE)?,
        })
    }
    pub fn qsa_cache(&self, capacity: usize) -> Result<QsaCache> {
        if !(1..=MAX_POS).contains(&capacity) {
            return Err(invalid("invalid KV capacity"));
        }
        if self.format != &BF16 {
            return Err(invalid(&format!(
                "a KV cache outside of pages is always BF16, not {}",
                self.format
            )));
        }
        Ok(QsaCache {
            format: self.format,
            keys: workspace::kv(&self.stream, capacity * 512)?,
            values: workspace::kv(&self.stream, capacity * 512)?,
            beside: None,
            compressed: workspace::kv(&self.stream, capacity.div_ceil(4) * 128)?,
            tail: workspace::kv(&self.stream, TAIL_WORDS)?,
            past: 0,
            capacity,
        })
    }
    /// The cache of the `layer`-th attention layer of a session that holds its KV in pages.
    pub(crate) fn qsa_cache_paged(
        &self,
        capacity: usize,
        layer: usize,
        pages: &std::rc::Rc<SessionPages>,
    ) -> Result<QsaCache> {
        if !(1..=MAX_POS).contains(&capacity) {
            return Err(invalid("invalid KV capacity"));
        }
        let (words, beside) = token_words(self.format);
        // The kernels take these bytes for what they were compiled for.
        let far = |array| {
            pages
                .address(layer, array)
                .wrapping_sub(pages.address(layer, kv::KEYS))
        };
        if pages.format() != self.format || (beside > 0 && far(kv::BESIDE) != self.beside) {
            return Err(invalid(&format!(
                "the pages are laid out for {} and not as the kernels for {} expect",
                pages.format(),
                self.format
            )));
        }
        // SAFETY: the layout of the pool gives every array of the slot room for `capacity`
        // tokens of these sizes, and this is the only view of the layer.
        let view = |array, len| unsafe {
            workspace::mapped(&self.stream, pages.address(layer, array), len, pages)
        };
        Ok(QsaCache {
            format: self.format,
            keys: view(kv::KEYS, capacity * words),
            values: view(kv::VALUES, capacity * words),
            beside: (beside > 0).then(|| view(kv::BESIDE, capacity * beside)),
            compressed: view(kv::INDEX, capacity.div_ceil(4) * 128),
            tail: workspace::kv(&self.stream, TAIL_WORDS)?,
            past: 0,
            capacity,
        })
    }
    pub fn rotary_step(&self, pos: usize) -> (Vec<u16>, Vec<u16>) {
        rotary(pos, 1, self.theta)
    }

    /// As [`AttentionOps::rotary_step`], at the position (T, H, W) `at`.
    pub fn rotary_step_at(&self, at: [usize; 3]) -> (Vec<u16>, Vec<u16>) {
        rotary_at(&[at], self.theta)
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    pub fn upload_rope(&self, past: usize, n: usize) -> Result<DeviceRope> {
        self.upload_rope_at(past, &text_positions(past, n).collect::<Vec<_>>())
    }

    /// As [`AttentionOps::upload_rope`], for the KV slots `[past .. past + n)` turned by the
    /// positions (T, H, W) `at`, one for each.
    pub fn upload_rope_at(&self, past: usize, at: &[[usize; 3]]) -> Result<DeviceRope> {
        let n = at.len();
        let (mut cos, sin) = rotary_at(at, self.theta);
        let half = cos.len();
        cos.extend_from_slice(&sin);
        Ok(DeviceRope {
            buf: workspace::upload(&self.stream, &cos)?,
            half,
            past,
            len: n,
        })
    }

    /// Write BF16 `cos` and `sin` RoPE tables for the positions (T, H, W) `at` into pinned host
    /// bytes: all `cos`, then all `sin`.
    pub(crate) fn fill_rope_host_bytes_at(&self, at: &[[usize; 3]], dst: &mut [u8]) {
        fill_rope_bytes(at, self.theta, dst);
    }
    fn project(&mut self, x: &Buf, w: &Buf, k: usize) -> Result<Scratch<u16>> {
        let (m, n) = (rows(x.len(), k)?, rows(w.len(), k)?);
        let mut y = workspace::uninit::<u16>(&self.stream, m * n)?;
        self.gemm
            .matmul_with_reduction(x, w, y.write(), m, n, k, Reduction::LibraryDefault)?;
        Ok(y)
    }
    pub fn delta(
        &mut self,
        x: &Buf,
        w: &DeltaWeights,
        cache: &mut DeltaCache,
    ) -> Result<Scratch<u16>> {
        self.delta_with_aux(x, w, cache, None)
    }

    pub(crate) fn delta_with_aux(
        &mut self,
        x: &Buf,
        w: &DeltaWeights,
        cache: &mut DeltaCache,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<Scratch<u16>> {
        let n = rows(x.len(), H)?;
        if n > MAX_POS {
            return Err(invalid("DeltaNet chunk too large"));
        }
        let tokens = n as i32;
        let (qkv_dim, z_dim, a_dim, b_dim) = (
            rows(w.qkv.len(), H)?,
            rows(w.z.len(), H)?,
            rows(w.a.len(), H)?,
            rows(w.b.len(), H)?,
        );
        let mut qkv_buf = workspace::uninit::<u16>(&self.stream, n * qkv_dim)?;
        let mut z = workspace::uninit::<u16>(&self.stream, n * z_dim)?;
        let mut a_buf = workspace::uninit::<u16>(&self.stream, n * a_dim)?;
        let mut beta_buf = workspace::uninit::<u16>(&self.stream, n * b_dim)?;
        let mut aux = aux;
        let use_m1_fast = n == 1 && aux.is_some();
        if let Some(aux) = aux.as_deref_mut() {
            aux.fork(&self.stream)?;
            live!(aux, aux.stream, "wait_main_delta");
            if n == 1 {
                aux.bf.matmul_m1_fast(x, &w.a, a_buf.write(), a_dim, H)?;
                aux.bf.matmul_m1_fast(x, &w.b, beta_buf.write(), b_dim, H)?;
                aux.bf.matmul_m1_fast(x, &w.z, z.write(), z_dim, H)?;
                self.gemm
                    .matmul_m1_fast(x, &w.qkv, qkv_buf.write(), qkv_dim, H)?;
            } else {
                aux.bf.matmul_with_reduction(
                    x,
                    &w.a,
                    a_buf.write(),
                    n,
                    a_dim,
                    H,
                    Reduction::LibraryDefault,
                )?;
                aux.bf.matmul_with_reduction(
                    x,
                    &w.b,
                    beta_buf.write(),
                    n,
                    b_dim,
                    H,
                    Reduction::LibraryDefault,
                )?;
                aux.bf.matmul_with_reduction(
                    x,
                    &w.z,
                    z.write(),
                    n,
                    z_dim,
                    H,
                    Reduction::LibraryDefault,
                )?;
                self.gemm.matmul_with_reduction(
                    x,
                    &w.qkv,
                    qkv_buf.write(),
                    n,
                    qkv_dim,
                    H,
                    Reduction::LibraryDefault,
                )?;
            }
            live!(aux, aux.stream, "delta_abz");
            live!(main, self.stream, "delta_qkv");
        } else {
            self.gemm.matmul_with_reduction(
                x,
                &w.qkv,
                qkv_buf.write(),
                n,
                qkv_dim,
                H,
                Reduction::LibraryDefault,
            )?;
            self.gemm.matmul_with_reduction(
                x,
                &w.z,
                z.write(),
                n,
                z_dim,
                H,
                Reduction::LibraryDefault,
            )?;
            self.gemm.matmul_with_reduction(
                x,
                &w.a,
                a_buf.write(),
                n,
                a_dim,
                H,
                Reduction::LibraryDefault,
            )?;
            self.gemm.matmul_with_reduction(
                x,
                &w.b,
                beta_buf.write(),
                n,
                b_dim,
                H,
                Reduction::LibraryDefault,
            )?;
        }
        let qkv = qkv_buf;
        let a = a_buf;
        let beta = beta_buf;
        let core = if n > 256 {
            let mut conv_v = workspace::uninit::<u16>(&self.stream, n * 4096)?;
            let mut q_norm = workspace::uninit::<f32>(&self.stream, n * 2048)?;
            let mut k_norm = workspace::uninit::<f32>(&self.stream, n * 2048)?;
            launch!(
                self.stream,
                &self.delta_conv_and_prep_qk,
                8,
                n.div_ceil(32),
                256,
                &qkv,
                &*w.conv,
                &cache.conv,
                &mut conv_v,
                &mut q_norm,
                &mut k_norm,
                &tokens
            );
            launch!(
                self.stream,
                &self.delta_conv_save_history,
                32,
                1,
                256,
                &qkv,
                &mut cache.conv,
                &tokens
            );
            drop(qkv);
            let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
            #[cfg(feature = "profile")]
            crate::profile::mark(&self.stream, "attention_other")?;
            live!(main, self.stream, "delta_conv");
            if let Some(aux) = aux {
                aux.join(&self.stream)?;
            }
            live!(main, self.stream, "wait_aux_delta");
            let num_chunks = n.div_ceil(64);
            let num_chunks_i32 = num_chunks as i32;
            let v_stride_i32 = 4096i32;
            let vec_elems = 32 * num_chunks * 64 * 128;
            let mut new_values = workspace::uninit::<f32>(&self.stream, vec_elems)?;
            let mut k_cumdecay = workspace::uninit::<f32>(&self.stream, vec_elems)?;
            let mut intra = workspace::uninit::<f32>(&self.stream, 32 * num_chunks * 64 * 64)?;
            let mut exp_cum = workspace::uninit::<f32>(&self.stream, 32 * num_chunks * 64)?;
            let mut end_scale = workspace::uninit::<f32>(&self.stream, 32 * num_chunks * 64)?;
            let mut chunk_decay = workspace::uninit::<f32>(&self.stream, 32 * num_chunks)?;
            launch!(
                self.stream,
                &self.delta_wy_phase1,
                num_chunks,
                32,
                256,
                &conv_v,
                &a,
                &beta,
                &*w.log_a,
                &*w.bias,
                &q_norm,
                &k_norm,
                &mut new_values,
                &mut k_cumdecay,
                &mut intra,
                &mut exp_cum,
                &mut end_scale,
                &mut chunk_decay,
                &tokens,
                &v_stride_i32
            );
            drop(conv_v);
            launch!(
                self.stream,
                &self.delta_wy_phase2,
                32,
                4,
                128,
                &q_norm,
                &k_norm,
                &new_values,
                &k_cumdecay,
                &intra,
                &exp_cum,
                &end_scale,
                &chunk_decay,
                &mut cache.state,
                &mut core,
                &tokens,
                &num_chunks_i32
            );
            core
        } else {
            let mut conv = workspace::uninit::<u16>(&self.stream, n * 8192)?;
            if n == 1 {
                launch!(
                    self.stream,
                    &self.delta_conv,
                    32,
                    1,
                    256,
                    &qkv,
                    &*w.conv,
                    &mut cache.conv,
                    &mut conv,
                    &tokens
                );
            } else {
                launch!(
                    self.stream,
                    &self.delta_conv_parallel,
                    8,
                    n.div_ceil(32),
                    256,
                    &qkv,
                    &*w.conv,
                    &cache.conv,
                    &mut conv,
                    &tokens
                );
                launch!(
                    self.stream,
                    &self.delta_conv_save_history,
                    32,
                    1,
                    256,
                    &qkv,
                    &mut cache.conv,
                    &tokens
                );
            }
            live!(main, self.stream, "delta_conv");
            if let Some(aux) = aux {
                aux.join(&self.stream)?;
            }
            live!(main, self.stream, "wait_aux_delta");
            let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
            #[cfg(feature = "profile")]
            crate::profile::mark(&self.stream, "attention_other")?;
            if n == 1 {
                if use_m1_fast {
                    launch!(
                        self.stream,
                        &self.delta_step_one_fast,
                        32,
                        4,
                        128,
                        &conv,
                        &a,
                        &beta,
                        &*w.log_a,
                        &*w.bias,
                        &mut cache.state,
                        &mut core
                    );
                } else {
                    launch!(
                        self.stream,
                        &self.delta_step_one,
                        32,
                        4,
                        32,
                        &conv,
                        &a,
                        &beta,
                        &*w.log_a,
                        &*w.bias,
                        &mut cache.state,
                        &mut core
                    );
                }
            } else {
                let mut q_norm = workspace::uninit::<f32>(&self.stream, n * 2048)?;
                let mut k_norm = workspace::uninit::<f32>(&self.stream, n * 2048)?;
                let mut decay = workspace::uninit::<f32>(&self.stream, n * 32)?;
                let mut rate = workspace::uninit::<f32>(&self.stream, n * 32)?;
                launch!(
                    self.stream,
                    &self.delta_prep,
                    n.div_ceil(4),
                    16,
                    128,
                    &conv,
                    &a,
                    &beta,
                    &*w.log_a,
                    &*w.bias,
                    &mut q_norm,
                    &mut k_norm,
                    &mut decay,
                    &mut rate,
                    &tokens
                );
                launch!(
                    self.stream,
                    &self.delta_scan_prepped,
                    32,
                    4,
                    32,
                    &conv,
                    &q_norm,
                    &k_norm,
                    &decay,
                    &rate,
                    &mut cache.state,
                    &mut core,
                    &tokens
                );
            }
            core
        };
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "delta_scan")?;
        live!(main, self.stream, "delta_scan");
        let gated = self
            .text
            .rms_norm(&core, &w.norm, 128, self.eps, Some(&z))?;
        live!(main, self.stream, "delta_norm");
        if use_m1_fast {
            let out_dim = rows(w.out.len(), 4096)?;
            let mut out = workspace::uninit::<u16>(&self.stream, out_dim)?;
            self.gemm
                .matmul_m1_fast(&gated, &w.out, out.write(), out_dim, 4096)?;
            Ok(out)
        } else {
            self.project(&gated, &w.out, 4096)
        }
    }

    /// Contiguous text positions starting at cache.past. No padding or packed sequences.
    pub fn qsa(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        cache: &mut QsaCache,
    ) -> Result<(Scratch<u16>, Scratch<i32>)> {
        let n = rows(x.len(), H)?;
        let rope = self.upload_rope(cache.past, n)?;
        self.qsa_with_rope(x, w, cache, &rope)
    }

    /// As `qsa`, reusing `(cos, sin)` uploaded once for all QSA layers in this step.
    pub fn qsa_with_rope(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        cache: &mut QsaCache,
        rope: &DeviceRope,
    ) -> Result<(Scratch<u16>, Scratch<i32>)> {
        let views = RopeViews {
            cos: rope.buf.slice(..rope.half),
            sin: rope.buf.slice(rope.half..),
            past: rope.past,
            len: rope.len,
        };
        self.qsa_with_rope_views(x, w, cache, &views, None)
    }

    pub(crate) fn qsa_with_rope_views(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        cache: &mut QsaCache,
        rope: &RopeViews<'_>,
        aux: Option<&mut crate::exec::AuxBranch>,
    ) -> Result<(Scratch<u16>, Scratch<i32>)> {
        let read = self.qsa_chunk(x, w, cache, rope, aux, true)?;
        Ok(read.expect("the rows attend"))
    }

    /// `qsa_with_rope_views`, or without `attend` only what it writes into the cache.
    fn qsa_chunk(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        cache: &mut QsaCache,
        rope: &RopeViews<'_>,
        aux: Option<&mut crate::exec::AuxBranch>,
        attend: bool,
    ) -> Result<Option<(Scratch<u16>, Scratch<i32>)>> {
        let (rope_cos, rope_sin, rope_past, rope_len) = (&rope.cos, &rope.sin, rope.past, rope.len);
        let n = rows(x.len(), H)?;
        if rope_past != cache.past || rope_len != n {
            return Err(invalid("RoPE position or length mismatch"));
        }
        if n > cache.capacity - cache.past {
            return Err(invalid("KV capacity exceeded"));
        }
        let past = cache.past as i32;
        let budget = self.budget as i32;
        let qg;
        let key;
        let value;
        let index;
        let mut index_done_on_aux = false;
        if let Some(aux) = aux {
            let (q_dim, k_dim, v_dim, idx_dim) = (
                rows(w.q.len(), H)?,
                rows(w.k.len(), H)?,
                rows(w.v.len(), H)?,
                rows(w.index.len(), H)?,
            );
            let mut qg_buf = workspace::uninit::<u16>(&self.stream, n * q_dim)?;
            let mut k_buf = workspace::uninit::<u16>(&self.stream, n * k_dim)?;
            let mut v_buf = workspace::uninit::<u16>(&self.stream, n * v_dim)?;
            let mut idx_buf = workspace::uninit::<u16>(&self.stream, n * idx_dim)?;
            aux.fork(&self.stream)?;
            live!(aux, aux.stream, "wait_main_qsa");
            aux.bf.matmul_with_reduction(
                x,
                &w.k,
                k_buf.write(),
                n,
                k_dim,
                H,
                Reduction::LibraryDefault,
            )?;
            aux.bf.matmul_with_reduction(
                x,
                &w.v,
                v_buf.write(),
                n,
                v_dim,
                H,
                Reduction::LibraryDefault,
            )?;
            live!(aux, aux.stream, "qsa_k_v");
            aux.bf.matmul_with_reduction(
                x,
                &w.index,
                idx_buf.write(),
                n,
                idx_dim,
                H,
                Reduction::LibraryDefault,
            )?;
            if n > 1 && past % 4 == 0 && n.is_multiple_of(4) {
                let start = past / 4;
                launch!(
                    aux.stream,
                    &self.qsa_index_chunk_fused,
                    n / 4,
                    1,
                    128,
                    &idx_buf,
                    rope_cos,
                    rope_sin,
                    &*w.ikn,
                    &mut cache.tail,
                    &mut cache.compressed,
                    &start,
                    &self.eps
                );
                index_done_on_aux = true;
            }
            live!(aux, aux.stream, "qsa_index");
            // Without them the kernel below makes queries of nothing, for nobody.
            if attend {
                self.gemm.matmul_with_reduction(
                    x,
                    &w.q,
                    qg_buf.write(),
                    n,
                    q_dim,
                    H,
                    Reduction::LibraryDefault,
                )?;
            }
            live!(main, self.stream, "qsa_q");
            aux.join(&self.stream)?;
            live!(main, self.stream, "wait_aux_qsa");
            qg = qg_buf;
            key = k_buf;
            value = v_buf;
            index = idx_buf;
        } else {
            qg = self.project(x, &w.q, H)?;
            key = self.project(x, &w.k, H)?;
            value = self.project(x, &w.v, H)?;
            index = self.project(x, &w.index, H)?;
        }
        let n_i32 = n as i32;
        let mut rq = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        let mut riq = workspace::uninit::<u16>(&self.stream, n * 512)?;
        if n >= 8 {
            launch!(
                self.stream,
                &self.qsa_prep_prefill,
                n,
                3,
                256,
                &qg,
                &key,
                &value,
                &index,
                &*w.qn,
                &*w.kn,
                &*w.iqn,
                rope_cos,
                rope_sin,
                &mut rq,
                &mut cache.keys,
                &mut cache.values,
                &mut riq,
                &past,
                &n_i32,
                &self.eps
            );
        } else {
            launch!(
                self.stream,
                &self.qsa_prep_fused,
                n,
                22,
                64,
                &qg,
                &key,
                &value,
                &index,
                &*w.qn,
                &*w.kn,
                &*w.iqn,
                rope_cos,
                rope_sin,
                &mut rq,
                &mut cache.keys,
                &mut cache.values,
                &mut riq,
                &past,
                &n_i32,
                &self.eps
            );
        }
        #[cfg(any(test, feature = "testing"))]
        if let Some(between) = &mut self.between {
            between()?;
        }
        if !index_done_on_aux {
            if n == 1 {
                launch!(
                    self.stream,
                    &self.qsa_index_fused,
                    1,
                    1,
                    128,
                    &index,
                    rope_cos,
                    rope_sin,
                    &*w.ikn,
                    &mut cache.tail,
                    &mut cache.compressed,
                    &past,
                    &self.eps
                );
            } else if past % 4 == 0 && n.is_multiple_of(4) {
                let start = past / 4;
                launch!(
                    self.stream,
                    &self.qsa_index_chunk_fused,
                    n / 4,
                    1,
                    128,
                    &index,
                    rope_cos,
                    rope_sin,
                    &*w.ikn,
                    &mut cache.tail,
                    &mut cache.compressed,
                    &start,
                    &self.eps
                );
            } else {
                let rem = past % 4;
                let count = rem + n as i32;
                let groups = (count as usize).div_ceil(4);
                let start = past / 4;
                let mut packed = workspace::zeros::<u16>(&self.stream, groups * 1024)?;
                let mut means = workspace::uninit::<u16>(&self.stream, groups * 128)?;
                launch!(
                    self.stream,
                    &self.pack_index,
                    count,
                    1,
                    256,
                    &index,
                    rope_cos,
                    rope_sin,
                    &cache.tail,
                    &mut packed,
                    &rem
                );
                launch!(
                    self.stream,
                    &self.group_index,
                    groups,
                    1,
                    128,
                    &packed,
                    &mut means,
                    &mut cache.tail,
                    &count
                );
                let means = self.text.rms_norm(&means, &w.ikn, 128, self.eps, None)?;
                launch!(
                    self.stream,
                    &self.index_rope,
                    groups,
                    1,
                    128,
                    &means,
                    &packed,
                    &mut cache.compressed,
                    &start
                );
            }
        }
        if !attend {
            cache.past += n;
            return Ok(None);
        }
        let mut picks = workspace::uninit::<i32>(&self.stream, n * (self.budget + 3))?;
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "attention_other")?;
        live!(main, self.stream, "qsa_write_kv");
        if (past as usize) + n <= self.budget {
            launch!(
                self.stream,
                &self.select_groups_short,
                n,
                1,
                256,
                &mut picks,
                &past,
                &budget
            );
        } else {
            let max_groups = ((past as usize) + n) / 4;
            let max_groups_i32 = max_groups as i32;
            let stride = self.budget + 3;
            let tile = score_tile(max_groups);
            #[cfg(test)]
            let tile = self.tile.unwrap_or(tile);
            let mut scores = workspace::uninit::<f32>(&self.stream, n.min(tile) * max_groups)?;
            for q_off in (0..n).step_by(tile) {
                let q_len = (n - q_off).min(tile);
                let q_len_i32 = q_len as i32;
                let sub_past = (past as usize + q_off) as i32;
                let riq_sub = riq.slice(q_off * 512..(q_off + q_len) * 512);
                let mut scores_sub = scores.write().slice_mut(..q_len * max_groups);
                let mut picks_sub = picks
                    .write()
                    .slice_mut(q_off * stride..(q_off + q_len) * stride);
                let (score_fn, score_y, score_threads) = if self.has_bf16_mma && max_groups > 1024 {
                    (&self.score_qsa_groups_mma, q_len.div_ceil(64), 256)
                } else {
                    (&self.score_qsa_groups, q_len.div_ceil(16), 256)
                };
                launch!(
                    self.stream,
                    score_fn,
                    max_groups.div_ceil(64),
                    score_y,
                    score_threads,
                    &riq_sub,
                    &cache.compressed,
                    &mut scores_sub,
                    &sub_past,
                    &q_len_i32,
                    &max_groups_i32
                );
                live!(main, self.stream, "qsa_score");
                let scores_view = scores_sub.into_view();
                launch!(
                    self.stream,
                    &self.select_groups_from_scores,
                    q_len,
                    1,
                    256,
                    &scores_view,
                    &mut picks_sub,
                    &sub_past,
                    &budget,
                    &max_groups_i32
                );
                live!(main, self.stream, "qsa_select");
            }
        }
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "select_groups")?;
        live!(main, self.stream, "qsa_select");
        let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "attention_other")?;
        if (past as usize) + n <= 256 {
            launch!(
                self.stream,
                &self.sparse_attention,
                n,
                16,
                256,
                &rq,
                &cache.keys,
                &cache.values,
                &qg,
                &picks,
                &mut core,
                &past,
                &budget
            );
        } else if n == 1 {
            let mut part_m = workspace::uninit::<f32>(&self.stream, 2 * 16 * 8)?;
            let mut part_l = workspace::uninit::<f32>(&self.stream, 2 * 16 * 8)?;
            let mut part_acc = workspace::uninit::<f32>(&self.stream, 2 * 16 * 8 * 256)?;
            launch!(
                self.stream,
                &self.sparse_attention_gqa_split,
                16,
                2,
                256,
                &rq,
                &cache.keys,
                &cache.values,
                &picks,
                &mut part_m,
                &mut part_l,
                &mut part_acc,
                &past,
                &budget
            );
            live!(main, self.stream, "qsa_attention");
            launch!(
                self.stream,
                &self.sparse_attention_gqa_reduce,
                16,
                1,
                256,
                &qg,
                &part_m,
                &part_l,
                &part_acc,
                &mut core
            );
            live!(main, self.stream, "qsa_reduce");
        } else {
            let (attn_fn, attn_threads) = if self.has_bf16_mma {
                (&self.sparse_attention_gqa_mma, 128)
            } else {
                (&self.sparse_attention_gqa, 256)
            };
            launch!(
                self.stream,
                attn_fn,
                n,
                2,
                attn_threads,
                &rq,
                &cache.keys,
                &cache.values,
                &qg,
                &picks,
                &mut core,
                &past,
                &budget
            );
        }
        #[cfg(feature = "profile")]
        crate::profile::mark(&self.stream, "sparse_attention")?;
        live!(main, self.stream, "qsa_attention");
        let output = self.project(&core, &w.o, 4096)?;
        live!(main, self.stream, "qsa_out");
        #[cfg(feature = "profile")]
        if crate::profile::hashing() {
            crate::profile::indices(&self.stream.clone_dtoh(&picks)?);
        }
        cache.past += n;
        Ok(Some((output, picks)))
    }

    /// What the rows of a decode step at the positions `past` need.
    pub(crate) fn regime(&self, past: impl IntoIterator<Item = usize>) -> Regime {
        Regime::of(past, self.budget, self.has_bf16_mma)
    }

    /// DeltaNet for the rows of a decode step, with the state of `layer`.
    pub(crate) fn delta_rows(
        &mut self,
        x: &Buf,
        w: &DeltaWeights,
        step: &Step<'_>,
        layer: usize,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<Scratch<u16>> {
        let n = step.rows;
        if x.len() != n * H {
            return Err(invalid("decode step shape mismatch"));
        }
        let (input, state) = (step.input(), step.state(layer));
        let mut qkv = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        let mut z = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        let mut a = workspace::uninit::<u16>(&self.stream, n * 32)?;
        let mut beta = workspace::uninit::<u16>(&self.stream, n * 32)?;
        aux.fork(&self.stream)?;
        live!(aux, aux.stream, "wait_main_delta");
        aux.bf.matmul_rows(x, &w.a, a.write(), n, 32, H)?;
        aux.bf.matmul_rows(x, &w.b, beta.write(), n, 32, H)?;
        aux.bf.matmul_rows(x, &w.z, z.write(), n, 4096, H)?;
        live!(aux, aux.stream, "delta_abz");
        self.gemm.matmul_rows(x, &w.qkv, qkv.write(), n, 8192, H)?;
        live!(main, self.stream, "delta_qkv");
        let mut conv = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        launch!(
            self.stream,
            &self.delta_conv_rows,
            32,
            n,
            256,
            &qkv,
            &*w.conv,
            &input,
            &state,
            &mut conv
        );
        live!(main, self.stream, "delta_conv");
        aux.join(&self.stream)?;
        live!(main, self.stream, "wait_aux_delta");
        let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        launch!(
            self.stream,
            &self.delta_step_rows,
            32,
            4 * n,
            128,
            &conv,
            &a,
            &beta,
            &*w.log_a,
            &*w.bias,
            &input,
            &state,
            &mut core
        );
        live!(main, self.stream, "delta_scan");
        // 32 groups per row: the lanes of this norm do not depend on the number of rows.
        let gated = self
            .text
            .rms_norm(&core, &w.norm, 128, self.eps, Some(&z))?;
        live!(main, self.stream, "delta_norm");
        let mut out = workspace::uninit::<u16>(&self.stream, n * H)?;
        self.gemm
            .matmul_rows(&gated, &w.out, out.write(), n, H, 4096)?;
        live!(main, self.stream, "delta_out");
        Ok(out)
    }

    /// DeltaNet rows for a speculative window. Recurrent state and convolution history stay
    /// untouched. The caller keeps `qkv` and supplies the journal until [`Self::delta_commit`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_window(
        &mut self,
        x: &Buf,
        w: &DeltaWeights,
        step: &Step<'_>,
        layer: usize,
        aux: &mut crate::exec::AuxBranch,
        qkv: &mut Scratch<u16>,
        journal: &mut CudaSlice<f32>,
    ) -> Result<Scratch<u16>> {
        let n = step.rows;
        if x.len() != n * H
            || qkv.len() < n * 8192
            || journal.len() < n * DELTA_JOURNAL_FLOATS_PER_ROW
        {
            return Err(invalid("decode window shape mismatch"));
        }
        let state = step.state(layer);
        let mut z = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        let mut a = workspace::uninit::<u16>(&self.stream, n * 32)?;
        let mut beta = workspace::uninit::<u16>(&self.stream, n * 32)?;
        aux.fork(&self.stream)?;
        live!(aux, aux.stream, "wait_main_delta");
        aux.bf.matmul_rows(x, &w.a, a.write(), n, 32, H)?;
        aux.bf.matmul_rows(x, &w.b, beta.write(), n, 32, H)?;
        aux.bf.matmul_rows(x, &w.z, z.write(), n, 4096, H)?;
        live!(aux, aux.stream, "delta_abz");
        self.gemm.matmul_rows(x, &w.qkv, qkv.write(), n, 8192, H)?;
        live!(main, self.stream, "delta_qkv");
        let mut conv = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        self.window_delta()?.delta_conv_window_rows(
            &self.stream,
            &*qkv,
            &w.conv,
            step,
            &state,
            conv.write(),
        )?;
        live!(main, self.stream, "delta_conv");
        aux.join(&self.stream)?;
        live!(main, self.stream, "wait_aux_delta");
        let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        self.window_delta()?.delta_window_rows(
            &self.stream,
            &conv,
            &a,
            &beta,
            &w.log_a,
            &w.bias,
            step,
            &state,
            core.write(),
            journal,
        )?;
        live!(main, self.stream, "delta_scan");
        let gated = self
            .text
            .rms_norm(&core, &w.norm, 128, self.eps, Some(&z))?;
        live!(main, self.stream, "delta_norm");
        let mut out = workspace::uninit::<u16>(&self.stream, n * H)?;
        self.gemm
            .matmul_rows(&gated, &w.out, out.write(), n, H, 4096)?;
        live!(main, self.stream, "delta_out");
        Ok(out)
    }

    /// Commit accepted DeltaNet rows. `qkv` is the projected input retained by the caller from
    /// [`Self::delta_window`].
    pub(crate) fn delta_commit(
        &mut self,
        qkv: &Scratch<u16>,
        step: &Step<'_>,
        layer: usize,
        accepted: &CudaSlice<i32>,
        journal: &CudaSlice<f32>,
    ) -> Result<()> {
        if qkv.len() < step.rows * 8192
            || accepted.len() < 16
            || journal.len() < step.rows * DELTA_JOURNAL_FLOATS_PER_ROW
        {
            return Err(invalid("decode commit shape mismatch"));
        }
        let state = step.state(layer);
        self.window_delta()?
            .delta_conv_commit_rows(&self.stream, qkv, step, &state, accepted)?;
        self.window_delta()?
            .delta_commit_rows(&self.stream, step, &state, accepted, journal)
    }

    /// Scores the groups of every row past the budget, against the compressed keys in `state`.
    fn score_rows(
        &self,
        query: &CudaSlice<u16>,
        scores: &mut CudaSlice<f32>,
        step: &Step<'_>,
        state: &CudaView<'_, u8>,
    ) -> Result<()> {
        let (input, regime) = (step.input(), step.regime);
        let (stride, fits) = (regime.stride as i32, self.budget as i32 / 4);
        if regime.scalar {
            let upto = if self.has_bf16_mma {
                SCALAR_GROUPS as i32
            } else {
                i32::MAX
            };
            let groups = regime.stride.min(upto as usize);
            launch!(
                self.stream,
                &self.score_rows_fn,
                groups.div_ceil(64),
                step.rows,
                256,
                query,
                &input,
                state,
                &mut *scores,
                &stride,
                &fits,
                &upto
            );
        }
        if regime.mma {
            let over = SCALAR_GROUPS as i32;
            launch!(
                self.stream,
                &self.score_rows_mma,
                regime.stride.div_ceil(64),
                step.rows,
                256,
                query,
                &input,
                state,
                scores,
                &stride,
                &over
            );
        }
        Ok(())
    }

    /// Picks the tokens that each row of a step attends to, by the scores of its groups. `best`
    /// holds [`best_len`] words per row for the slices of long rows.
    fn select_rows(
        &self,
        scores: &CudaSlice<f32>,
        best: &mut CudaSlice<i32>,
        picks: &mut CudaSlice<i32>,
        step: &Step<'_>,
    ) -> Result<()> {
        let (input, budget, stride) = (step.input(), self.budget as i32, step.regime.stride);
        check_groups(stride)?;
        if best.len() < step.rows * best_len(stride) {
            return Err(invalid("too little room for the best groups of the slices"));
        }
        let (rows, slices, parts) = (step.rows, slices(stride), merged_parts(stride));
        let stride = stride as i32;
        // The best of the slices of all rows, then what is left of them after the level between.
        let (mut best, mut merged) = best.split_at_mut(rows * slices * 1024);
        if slices != 0 {
            launch!(
                self.stream,
                &self.select_slices,
                slices,
                rows,
                256,
                scores,
                &mut best,
                &input,
                &budget,
                &stride
            );
        }
        let best = best.into_view();
        if parts != 0 {
            launch!(
                self.stream,
                &self.merge_slices,
                parts,
                rows,
                256,
                &best,
                &mut merged,
                &input,
                &budget,
                &stride
            );
            let merged = merged.into_view();
            launch!(
                self.stream,
                &self.select_merged_rows,
                rows,
                1,
                256,
                &merged,
                picks,
                &input,
                &budget,
                &stride
            );
            return Ok(());
        }
        launch!(
            self.stream,
            &self.select_rows_fn,
            rows,
            1,
            256,
            scores,
            &best,
            picks,
            &input,
            &budget,
            &stride
        );
        Ok(())
    }

    /// Sparse attention for the rows of a decode step, with the KV arrays of `layer`. The caller
    /// backed them for the new positions, and advances the caches afterwards.
    pub(crate) fn qsa_rows(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        step: &Step<'_>,
        layer: usize,
        aux: &mut crate::exec::AuxBranch,
    ) -> Result<Scratch<u16>> {
        self.qsa_rows_inner(x, w, step, layer, aux, None)
    }

    /// QSA for a speculative window. The index state is journaled after every row and can later
    /// be restored with [`Self::qsa_commit_rows`]. All other launches are the ordinary row path.
    pub(crate) fn qsa_rows_window(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        step: &Step<'_>,
        layer: usize,
        aux: &mut crate::exec::AuxBranch,
        journal: &mut Scratch<u16>,
    ) -> Result<Scratch<u16>> {
        if journal.len() < step.rows * JOURNAL_WORDS {
            return Err(invalid("QSA window journal shape mismatch"));
        }
        self.qsa_rows_inner(x, w, step, layer, aux, Some(journal))
    }

    /// Apply the accepted rows recorded in `step.input().count` to the QSA index state.
    pub(crate) fn qsa_commit_rows(
        &mut self,
        step: &Step<'_>,
        layer: usize,
        journal: &Scratch<u16>,
    ) -> Result<()> {
        if journal.len() < step.rows * JOURNAL_WORDS {
            return Err(invalid("QSA window journal shape mismatch"));
        }
        let state = step.state(layer);
        let input = step.input();
        let commit_rows = self.window_qsa_module()?.commit_rows.clone();
        launch!(
            self.stream,
            &commit_rows,
            16,
            1,
            128,
            &input,
            &state,
            &**journal
        );
        Ok(())
    }

    /// Whether the window kernels of DeltaNet and of QSA are compiled.
    #[cfg(test)]
    pub(crate) fn windows_compiled(&self) -> [bool; 2] {
        [self.window.is_some(), self.window_qsa.is_some()]
    }

    #[cfg(test)]
    pub(crate) fn qsa_window_journal(&self, rows: usize) -> Result<Scratch<u16>> {
        WindowQsa::journal(&self.stream, rows)
    }

    fn window_qsa_module(&mut self) -> Result<&WindowQsa> {
        if self.window_qsa.is_none() {
            let module = window_qsa_module(self.stream.context(), self.format, self.beside)?;
            self.window_qsa = Some(WindowQsa::new(module)?);
        }
        Ok(self.window_qsa.as_ref().unwrap())
    }

    fn qsa_rows_inner(
        &mut self,
        x: &Buf,
        w: &QsaWeights,
        step: &Step<'_>,
        layer: usize,
        aux: &mut crate::exec::AuxBranch,
        journal: Option<&mut Scratch<u16>>,
    ) -> Result<Scratch<u16>> {
        let n = step.rows;
        if x.len() != n * H {
            return Err(invalid("decode step shape mismatch"));
        }
        let (input, state, regime) = (step.input(), step.state(layer), step.regime);
        let budget = self.budget as i32;
        let mut qg = workspace::uninit::<u16>(&self.stream, n * 8192)?;
        let mut key = workspace::uninit::<u16>(&self.stream, n * 512)?;
        let mut value = workspace::uninit::<u16>(&self.stream, n * 512)?;
        let mut index = workspace::uninit::<u16>(&self.stream, n * 640)?;
        let mut picks = workspace::uninit::<i32>(&self.stream, n * (self.budget + 3))?;
        aux.fork(&self.stream)?;
        live!(aux, aux.stream, "wait_main_qsa");
        aux.bf.matmul_rows(x, &w.k, key.write(), n, 512, H)?;
        aux.bf.matmul_rows(x, &w.v, value.write(), n, 512, H)?;
        live!(aux, aux.stream, "qsa_k_v");
        aux.bf.matmul_rows(x, &w.index, index.write(), n, 640, H)?;
        if let Some(journal) = journal {
            let index_rows = self.window_qsa_module()?.index_rows.clone();
            launch!(
                aux.stream,
                &index_rows,
                n,
                1,
                128,
                &index,
                &*w.ikn,
                &input,
                &state,
                journal.write(),
                &self.eps
            );
        } else {
            launch!(
                aux.stream,
                &self.qsa_index_rows,
                n,
                1,
                128,
                &index,
                &*w.ikn,
                &input,
                &state,
                &self.eps
            );
        }
        if regime.stride == 0 {
            launch!(
                aux.stream,
                &self.select_short_rows,
                n,
                1,
                256,
                &mut picks,
                &input,
                &budget
            );
        }
        live!(aux, aux.stream, "qsa_index");
        self.gemm.matmul_rows(x, &w.q, qg.write(), n, 8192, H)?;
        live!(main, self.stream, "qsa_q");
        aux.join(&self.stream)?;
        live!(main, self.stream, "wait_aux_qsa");
        let mut rq = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        let mut riq = workspace::uninit::<u16>(&self.stream, n * 512)?;
        launch!(
            self.stream,
            &self.qsa_prep_rows,
            n,
            22,
            64,
            &qg,
            &key,
            &value,
            &index,
            &*w.qn,
            &*w.kn,
            &*w.iqn,
            &input,
            &state,
            &mut rq,
            &mut riq,
            &self.eps
        );
        #[cfg(any(test, feature = "testing"))]
        if let Some(between) = &mut self.between {
            between()?;
        }
        live!(main, self.stream, "qsa_write_kv");
        if regime.stride != 0 {
            let mut scores = workspace::uninit::<f32>(&self.stream, n * regime.stride)?;
            self.score_rows(&riq, scores.write(), step, &state)?;
            live!(main, self.stream, "qsa_score");
            // By the stride and not by the positions: the step may be recorded.
            let mut best = workspace::uninit::<i32>(&self.stream, n * best_len(regime.stride))?;
            self.select_rows(&scores, best.write(), picks.write(), step)?;
            live!(main, self.stream, "qsa_select");
        }
        let mut core = workspace::uninit::<u16>(&self.stream, n * 4096)?;
        if regime.small {
            launch!(
                self.stream,
                &self.sparse_attention_rows,
                n,
                16,
                256,
                &rq,
                &input,
                &state,
                &qg,
                &picks,
                &mut core,
                &budget
            );
        }
        if regime.split {
            let mut part_m = workspace::uninit::<f32>(&self.stream, n * 2 * 16 * 8)?;
            let mut part_l = workspace::uninit::<f32>(&self.stream, n * 2 * 16 * 8)?;
            let mut part_acc = workspace::uninit::<f32>(&self.stream, n * 2 * 16 * 8 * 256)?;
            launch!(
                self.stream,
                &self.sparse_attention_split_rows,
                16,
                2 * n,
                256,
                &rq,
                &input,
                &state,
                &picks,
                &mut part_m,
                &mut part_l,
                &mut part_acc,
                &budget
            );
            live!(main, self.stream, "qsa_attention");
            launch!(
                self.stream,
                &self.sparse_attention_reduce_rows,
                16,
                n,
                256,
                &qg,
                &input,
                &part_m,
                &part_l,
                &part_acc,
                &mut core
            );
            live!(main, self.stream, "qsa_reduce");
        }
        live!(main, self.stream, "qsa_attention");
        let mut out = workspace::uninit::<u16>(&self.stream, n * H)?;
        self.gemm
            .matmul_rows(&core, &w.o, out.write(), n, H, 4096)?;
        live!(main, self.stream, "qsa_out");
        Ok(out)
    }
}

/// What the scores of a prompt read take at most: those of 512 rows over the 65,536 groups of
/// 262,144 tokens.
const SCORE_BYTES: usize = 128 << 20;

/// Rows of a prompt that are scored and selected at a time over `groups` groups: 512, and beyond
/// 65,536 groups as many fewer as [`SCORE_BYTES`] asks for. Every one is a multiple of 64, so a row
/// keeps its place in its block of `score_qsa_groups_mma`, and with it every bit of its scores.
fn score_tile(groups: usize) -> usize {
    let fits = |rows: &usize| rows * groups * size_of::<f32>() <= SCORE_BYTES;
    [512, 256].into_iter().find(fits).unwrap_or(128)
}

/// The most that the scores of a step take in the workspace, for sessions of up to `positions` tokens:
/// those of a prompt read, or those of a decode step with room for its best groups.
pub(crate) fn score_bytes(positions: usize) -> usize {
    let groups = positions / 4;
    let table = score_tile(groups) * groups * size_of::<f32>();
    // A longer prompt went through the full table of 512 rows on its way.
    let prompt = match score_tile(groups) {
        512 => table,
        _ => table.max(SCORE_BYTES),
    };
    let stride = groups.next_power_of_two();
    let step = crate::step::MAX_ROWS * (stride + best_len(stride)) * size_of::<f32>();
    prompt.max(step)
}

/// The most groups in a row that the selection of a decode step reads.
const MOST_GROUPS: usize = 262_144;
const _: () = assert!(MAX_POS / 4 <= MOST_GROUPS);

/// Refuses a step whose rows have room for more than [`MOST_GROUPS`] groups. The kernels would
/// leave out what lies behind them, and no error would say so.
fn check_groups(stride: usize) -> Result<()> {
    if stride > MOST_GROUPS {
        return Err(invalid(&format!(
            "a decode step over rows of up to {stride} groups of four tokens: the selection reads \
             {MOST_GROUPS} at most"
        )));
    }
    Ok(())
}

/// Slices of 4096 groups that `select_slices` cuts a row of `stride` scores into. None for a row that
/// one block reads.
fn slices(stride: usize) -> usize {
    if stride > 8192 { stride / 4096 } else { 0 }
}

/// Parts of eight slices whose best `merge_slices` brings together. None for a row whose slices leave
/// no more than one block reads.
fn merged_parts(stride: usize) -> usize {
    if stride > 65_536 { stride / 32_768 } else { 0 }
}

/// Words that the selection of a row of `stride` scores needs: a score and a group for each of the
/// 512 best of every slice and of every part.
fn best_len(stride: usize) -> usize {
    (slices(stride) + merged_parts(stride)) * 1024
}

fn check_picks(got: &[i32], want: &[u8], past: usize, n: usize, budget: usize) -> Result<()> {
    let stride = budget + 3;
    if got.len() != n * stride || want.len() != got.len() * 4 {
        return Err(invalid("indexer shape mismatch"));
    }
    for (i, (a, b)) in got
        .chunks_exact(stride)
        .zip(want.chunks_exact(stride * 4))
        .enumerate()
    {
        let mut x = a.to_vec();
        let mut y: Vec<_> = b
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        x.sort_unstable();
        y.sort_unstable();
        if x != y
            || x.iter().any(|&v| v < -1 || v > (past + i) as i32)
            || x.windows(2).any(|p| p[0] >= 0 && p[0] == p[1])
        {
            return Err(RuntimeError::Verification(format!(
                "indexer mismatch at query {}",
                past + i
            )));
        }
    }
    Ok(())
}

/// Compare selections where the budget drops groups. Scores of neighbours are close, so a swapped
/// group is judged by how far its reference score lies from the lowest one the reference kept.
/// Returns the number of queries with another set and the farthest swap against the best score.
fn swapped_groups(
    got: &[i32],
    want: &[i32],
    scores: &[f32],
    past: usize,
    budget: usize,
) -> Result<(usize, f64)> {
    let stride = budget + 3;
    let n = got.len() / stride;
    let groups = rows(scores.len(), n)?;
    if n == 0 || got.len() != n * stride || want.len() != got.len() {
        return Err(invalid("indexer shape mismatch"));
    }
    let (mut different, mut farthest) = (0, 0f64);
    for i in 0..n {
        let full = (past + i + 1) / 4;
        let wrong = || RuntimeError::Verification(format!("malformed selection at {}", past + i));
        // Every selection is whole visible groups up to the budget, then the open group.
        let read = |picks: &[i32]| -> Result<Vec<bool>> {
            let mut picks: Vec<_> = picks.iter().copied().filter(|&p| p != -1).collect();
            picks.sort_unstable();
            let kept = full.min(budget / 4) * 4;
            let tail: Vec<_> = (full * 4..=past + i).map(|p| p as i32).collect();
            if picks.len() != kept + tail.len() || picks[kept..] != tail {
                return Err(wrong());
            }
            let mut set = vec![false; full];
            for group in picks[..kept].as_chunks::<4>().0 {
                let g = usize::try_from(group[0]).map_err(|_| wrong())? / 4;
                if g >= full || set[g] || (0..4).any(|j| group[j] as usize != g * 4 + j) {
                    return Err(wrong());
                }
                set[g] = true;
            }
            Ok(set)
        };
        let row = i * stride..(i + 1) * stride;
        let (a, b) = (read(&got[row.clone()])?, read(&want[row])?);
        if a == b {
            continue;
        }
        different += 1;
        let score = &scores[i * groups..][..full];
        let best = score.iter().copied().fold(f32::MIN_POSITIVE, f32::max);
        let cut = (0..full)
            .filter(|&g| b[g])
            .map(|g| score[g])
            .fold(f32::INFINITY, f32::min);
        for g in (0..full).filter(|&g| a[g] != b[g]) {
            farthest = farthest.max(f64::from((score[g] - cut).abs() / best));
        }
    }
    Ok((different, farthest))
}

pub(crate) fn kv_new(all: &[u16], past: usize, n: usize) -> Vec<u16> {
    let mut flat = Vec::with_capacity(n * 512);
    for h in 0..2 {
        for t in past..past + n {
            let offset = t * 512 + h * 256;
            flat.extend_from_slice(&all[offset..offset + 256]);
        }
    }
    flat
}

pub(crate) fn reference_kv(all: &[u16], past: usize, n: usize) -> Result<Vec<u16>> {
    if all.len() != (past + n) * 512 {
        return Err(invalid("invalid reference KV size"));
    }
    let mut flat = Vec::with_capacity(n * 512);
    for head in all.chunks_exact((n + past) * 256) {
        flat.extend_from_slice(&head[past * 256..]);
    }
    Ok(flat)
}

/// `chunk` feeds each saved input in pieces of that many tokens, as the runtime reads a prompt.
/// The reference must have read the same pieces: GEMM rounding depends on the number of rows.
/// With `RLLM_KV_FORMAT` another KV format is held to the same inputs, beside all the checks of
/// BF16.
pub fn replay_attention(
    dir: &Path,
    reference: &Path,
    gpu: usize,
    chunk: Option<usize>,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    let options = ReplayOptions {
        chunk,
        ..Default::default()
    };
    replay_attention_with(dir, reference, gpu, &options, summary)
}

/// Replays saved attention and DeltaNet blocks across `layers` (`start..end`).
pub fn replay_attention_layers(
    dir: &Path,
    reference: &Path,
    gpu: usize,
    chunk: Option<usize>,
    layers: std::ops::Range<usize>,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    let options = ReplayOptions {
        chunk,
        layers: Some(layers),
        ..Default::default()
    };
    replay_attention_with(dir, reference, gpu, &options, summary)
}

/// As [`replay_attention`], for what `options` ask for. A prompt with images turns by the positions
/// (T, H, W) that the model gives its tokens, held to those of the reference. Two things differ for
/// such a prompt, because its reference read it in one piece and kept no scores of the indexer:
/// - read in pieces, its compressed keys are held to the limit of the keys, as those past 4,096
///   tokens are, and not to the bit;
/// - past the budget, queries that select other groups are counted and not judged.
pub fn replay_attention_with(
    dir: &Path,
    reference: &Path,
    gpu: usize,
    options: &ReplayOptions<'_>,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    let (config, manifest) = Manifest::read(dir, Identity::default())?;
    let t = &config.text_config;
    let layers = options.layers(t.num_hidden_layers)?;
    let chunk = options.chunk;
    let run: RunReport = serde_json::from_slice(&fs::read(reference.join("run.json"))?)?;
    let tol: ToleranceFile = serde_json::from_slice(&fs::read(reference.join("tolerance.json"))?)?;
    if run.run.layers != t.num_hidden_layers || run.run.prompts.is_empty() {
        return Err(invalid("incomplete attention reference"));
    }
    let prompts = options.prompts(run)?;
    let images = prompts.iter().map(|p| options.images(p));
    let images = images.collect::<Result<Vec<_>>>()?;
    let limit = |key: &str| {
        tol.blocks
            .get(key)
            .and_then(|v| v.limit.as_ref())
            .ok_or_else(|| invalid(&format!("missing {key} tolerance")))
    };
    let ctx = CudaContext::new(gpu)?;
    println!("GPU {}", GpuDeviceInfo::probe(&ctx, gpu)?.name);
    let stream = ctx.new_stream()?;
    let mut ops = AttentionOps::new(stream.clone(), t)?;
    let mut stats = BTreeMap::<&str, Metrics>::new();
    let mut queries = 0;
    let mut counts = [0usize; 2];
    let longest = prompts
        .iter()
        .map(|p| p.ids.len())
        .max()
        .unwrap_or_default();
    let step_tokens = chunk.unwrap_or(longest).min(longest).max(1);
    let mut windows = crate::weights::ReplayWindows::new(dir, &manifest, &stream)
        .with_chunk_and_positions(step_tokens, longest + 1);
    let format = KvFormat::from_env()?;
    let mut other = (*format != BF16)
        .then(|| FormatReplay::new(&stream, t, format, longest + 1))
        .transpose()?;
    if other.is_some() && images.iter().any(|images| !images.is_empty()) {
        return Err(invalid("prompts with images are replayed in BF16 only"));
    }
    let (mut swaps, mut over_budget) = (0, 0);
    let (mut unjudged, mut unjudged_swaps) = (0, 0);
    for (i, kind) in t
        .layer_types
        .iter()
        .enumerate()
        .skip(layers.start)
        .take(layers.len())
    {
        let pool = windows.layer(i)?;
        let workspace = crate::workspace::Workspace::new(&pool)?;
        let _guard = workspace.enter();
        let weights = AttentionWeights::load(&pool, i)?;
        let linear = *kind == LayerType::LinearAttention;
        let name = if linear { "linear_attn" } else { "self_attn" };
        let at = format!("layers.{i}.{name}");
        for (prompt, images) in prompts.iter().zip(&images) {
            // Whether every piece here is one of the reference.
            let same_pieces = images.is_empty() || chunk.is_none_or(|c| prompt.ids.len() <= c);
            let mut delta = linear.then(|| ops.delta_cache()).transpose()?;
            let mut qsa = (!linear)
                .then(|| ops.qsa_cache(prompt.ids.len() + 1))
                .transpose()?;
            if let Some(other) = other.as_mut().filter(|_| !linear) {
                other.start()?;
            }
            for step in ["prefill", "decode"] {
                let path = reference.join(&prompt.name).join(step);
                let mut file = SavedTensors::open(&path.join(format!("layer_{i:02}.safetensors")))?;
                let label = format!("layer {i} {} {step}", prompt.name);
                let (_, host) = file.read_bf16(&format!("{at}.in.0"))?;
                let n = rows(host.len(), H)?;
                if n != if step == "prefill" {
                    prompt.ids.len()
                } else {
                    1
                } {
                    return Err(invalid("token count mismatch"));
                }
                let pieces = || host.chunks(chunk.unwrap_or(n).max(1) * H);
                let mut y = Vec::with_capacity(host.len());
                let mut check =
                    |key: &'static str, actual: &[u16], expected: &[u16]| -> Result<()> {
                        stats.entry(key).or_default().check(
                            &format!("{label} {key}"),
                            actual,
                            expected,
                            limit(key)?,
                        )
                    };
                match &weights {
                    AttentionWeights::Delta(w) => {
                        let cache = delta.as_mut().unwrap();
                        for piece in pieces() {
                            let x = stream.clone_htod(piece)?;
                            y.extend(stream.clone_dtoh(&ops.delta(&x, w, cache)?)?);
                        }
                        check(
                            "linear_attn.conv_state",
                            &stream.clone_dtoh(&cache.conv)?,
                            &file.read_bf16("cache.conv_states.0")?.1,
                        )?;
                        check(
                            "linear_attn.out",
                            &y,
                            &file.read_bf16(&format!("{at}.out"))?.1,
                        )?;
                        let d = diff_f32(
                            &stream.clone_dtoh(&cache.state)?,
                            &file.read_f32("cache.recurrent_states.0")?.1,
                        )?;
                        stats.entry("linear_attn.state").or_default().record(
                            &format!("{label} state"),
                            d,
                            limit("linear_attn.state")?,
                        )?;
                        counts[0] += 1;
                    }
                    AttentionWeights::Qsa(w) => {
                        let cache = qsa.as_mut().unwrap();
                        let past = cache.past;
                        let mut inputs = SavedTensors::open(&path.join("inputs.safetensors"))?;
                        let mask = inputs.read_i64("mask")?.1;
                        if !mask.iter().copied().eq(0..=(past + n) as i64) {
                            return Err(invalid("expected contiguous text mask"));
                        }
                        let positions = crate::prompt_image::positions(images, past, n);
                        if !images.is_empty() {
                            let (shape, want) = inputs.read_i64("positions")?;
                            let got =
                                (0..3).flat_map(|axis| positions.iter().map(move |p| p[axis]));
                            if shape != [3, n as u64] || !got.map(|p| p as i64).eq(want) {
                                return Err(RuntimeError::Verification(format!(
                                    "{label} positions are not those of the reference"
                                )));
                            }
                        }
                        let (cos, sin) = rotary_at(&positions, ops.theta);
                        let ref_cos = inputs.read_bf16("cos")?.1;
                        let ref_sin = inputs.read_bf16("sin")?.1;
                        if past + n <= 4096 {
                            exact("cos", &cos, &ref_cos)?;
                            exact("sin", &sin, &ref_sin)?;
                        } else {
                            let d_cos = crate::replay::diff_bf16(&cos, &ref_cos)?;
                            let d_sin = crate::replay::diff_bf16(&sin, &ref_sin)?;
                            if d_cos.max_abs > 0.0078125 || d_sin.max_abs > 0.0078125 {
                                return Err(invalid(&format!(
                                    "rotary table mismatch past 4096: cos max_abs={} sin max_abs={}",
                                    d_cos.max_abs, d_sin.max_abs
                                )));
                            }
                        }
                        let mut picks = Vec::with_capacity(n * (ops.budget + 3));
                        for piece in pieces() {
                            let x = stream.clone_htod(piece)?;
                            let at = cache.past - past;
                            let at = &positions[at..at + piece.len() / H];
                            let rope = ops.upload_rope_at(cache.past, at)?;
                            let (out, picked) = ops.qsa_with_rope(&x, w, cache, &rope)?;
                            y.extend(stream.clone_dtoh(&out)?);
                            picks.extend(stream.clone_dtoh(&picked)?);
                        }
                        for (key, buf, refkey) in [
                            ("self_attn.keys", &cache.keys, "cache.keys"),
                            ("self_attn.values", &cache.values, "cache.values"),
                        ] {
                            check(
                                key,
                                &kv_new(&stream.clone_dtoh(buf)?, past, n),
                                &reference_kv(&file.read_bf16(refkey)?.1, past, n)?,
                            )?;
                        }
                        let out = file.read_bf16(&format!("{at}.out.0"))?.1;
                        check("self_attn.out", &y, &out)?;
                        if let Some(other) = &mut other {
                            other.check(&label, pieces(), w, (cache, &picks), &out)?;
                        }
                        let (meta, indices) = file.read_raw(&format!("{at}.indexer.out"))?;
                        if meta.dtype != SavedDtype::I32 {
                            return Err(invalid("indexer must be I32"));
                        }
                        if past + n > ops.budget {
                            let want: Vec<_> = indices
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&b| i32::from_le_bytes(b))
                                .collect();
                            if !images.is_empty() {
                                // Only the sets can be compared: scores of zero swap at no cost.
                                let none = vec![0f32; n * ((past + n) / 4)];
                                let budget = ops.budget;
                                unjudged_swaps +=
                                    swapped_groups(&picks, &want, &none, past, budget)?.0;
                                unjudged += (past..past + n)
                                    .filter(|p| (p + 1) / 4 > budget / 4)
                                    .count();
                            } else {
                                let scores = file.read_f32(&format!("{at}.indexer.scores"))?.1;
                                let (different, farthest) =
                                    swapped_groups(&picks, &want, &scores, past, ops.budget)?;
                                println!(
                                    "{label} other groups at {different} of {n} queries, farthest swap {farthest:.6}"
                                );
                                swaps += different;
                                over_budget += (past..past + n)
                                    .filter(|p| (p + 1) / 4 > ops.budget / 4)
                                    .count();
                                stats.entry("self_attn.selection").or_default().record(
                                    &format!("{label} selection"),
                                    DiffMetrics {
                                        max_abs: farthest,
                                        max_ref: 1.0,
                                        rel_l2: 0.0,
                                        peak: farthest,
                                    },
                                    limit("self_attn.selection")?,
                                )?;
                            }
                        } else {
                            check_picks(&picks, &indices, past, n, ops.budget)?;
                        }
                        let got_tail = stream.clone_dtoh(&cache.tail)?;
                        let want_tail = file.read_bf16("cache.compression_tails.indexer")?.1;
                        let got_comp = stream
                            .clone_dtoh(&cache.compressed.slice(..cache.past.div_ceil(4) * 128))?;
                        let want_comp = file.read_bf16("cache.compressed_states.indexer")?.1;
                        if past + n <= 4096 && same_pieces {
                            exact(&format!("{label} index tail"), &got_tail, &want_tail)?;
                            exact(&format!("{label} compressed keys"), &got_comp, &want_comp)?;
                        } else {
                            let rem = cache.past % 4;
                            let key_lim = limit("self_attn.keys")?;
                            exact(
                                &format!("{label} index tail pad"),
                                &got_tail[rem * 256..],
                                &want_tail[rem * 256..],
                            )?;
                            if rem > 0 {
                                let m = crate::replay::diff_bf16(
                                    &got_tail[..rem * 256],
                                    &want_tail[..rem * 256],
                                )?;
                                if m.rel_l2 > key_lim.rel_l2
                                    || m.peak > key_lim.max_abs_over_max_ref
                                {
                                    return Err(RuntimeError::Verification(format!(
                                        "{label} index tail outside self_attn.keys limit: {m:?} vs {key_lim:?}"
                                    )));
                                }
                            }
                            let mc = crate::replay::diff_bf16(&got_comp, &want_comp)?;
                            if mc.rel_l2 > key_lim.rel_l2 || mc.peak > key_lim.max_abs_over_max_ref
                            {
                                return Err(RuntimeError::Verification(format!(
                                    "{label} compressed keys outside self_attn.keys limit: {mc:?} vs {key_lim:?}"
                                )));
                            }
                        }
                        queries += n;
                        counts[1] += 1;
                    }
                }
            }
        }
        println!("layer {i} {name} OK");
    }
    ctx.check_err()?;
    let slice = &t.layer_types[layers.clone()];
    let per_layer = prompts.len() * 2;
    let linear = slice
        .iter()
        .filter(|&&kind| kind == LayerType::LinearAttention)
        .count();
    let full = layers.len() - linear;
    let expected_queries = prompts.iter().map(|p| p.ids.len() + 1).sum::<usize>() * full;
    if unjudged > 0 {
        println!(
            "SELECTION NOT JUDGED: {unjudged_swaps} of {unjudged} queries over the budget select other groups"
        );
    }
    if over_budget > 0 {
        let share = swaps as f64 / over_budget as f64;
        println!("SELECTION_RAW swaps={swaps} over_budget={over_budget}");
        println!("selection differs at {swaps} of {over_budget} queries over the budget");
        stats.entry("self_attn.selection").or_default().record(
            "share of queries with other groups",
            DiffMetrics {
                max_abs: 0.0,
                max_ref: 1.0,
                rel_l2: share,
                peak: 0.0,
            },
            limit("self_attn.selection")?,
        )?;
    }
    let expected_stats = if linear > 0 { 3 } else { 0 }
        + if full > 0 {
            3 + usize::from(over_budget > 0)
        } else {
            0
        };
    if counts != [linear * per_layer, full * per_layer]
        || queries != expected_queries
        || stats.len() != expected_stats
    {
        return Err(invalid("incomplete attention replay"));
    }
    summary.exact("qsa_queries", queries);
    for (key, metric) in stats {
        metric.report(summary, key);
    }
    if let Some(other) = other {
        if other.cases != full * per_layer {
            return Err(invalid("incomplete replay of the KV format"));
        }
        other.finish(summary)?;
    }
    println!(
        "ATTENTION_OK delta={} qsa={} queries={queries}",
        counts[0], counts[1]
    );
    Ok(())
}

#[cfg(any(test, feature = "testing"))]
pub(crate) mod testing {
    use super::*;
    use crate::step::testing::noise;

    /// The config of the checkpoint, with the fields that the shortened copy leaves out.
    pub fn config() -> Result<TextConfig> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
        );
        let config = rllm_checkpoint::qwen4::Config::parse(&fs::read(path)?)?;
        let mut t = config.text_config;
        t.indexer_budget = Some(2048);
        t.output_gate_type = Some("sigmoid".into());
        t.hidden_act = Some("silu".into());
        t.rms_norm_eps = Some(1e-6);
        t.rope_parameters.rope_theta = Some(1e7);
        Ok(t)
    }

    /// Sparse attention weights of noise.
    pub fn qsa(s: &Arc<CudaStream>, seed: u64) -> Result<QsaWeights> {
        let w = |len: usize, at: u64| noise(s, len, seed + at).map(Weight::from);
        Ok(QsaWeights {
            q: w(8192 * H, 1)?,
            k: w(512 * H, 2)?,
            v: w(512 * H, 3)?,
            o: w(4096 * H, 4)?,
            qn: w(256, 5)?,
            kn: w(256, 6)?,
            index: w(640 * H, 7)?,
            iqn: w(128, 8)?,
            ikn: w(128, 9)?,
        })
    }

    /// What one row of a QSA block gives, in FP32 on the CPU, if it stands at `past` and attends to
    /// exactly `tokens`. `kv` are the keys and the values as the cache gives them back.
    #[cfg(test)]
    pub fn attend(
        s: &Arc<CudaStream>,
        w: &QsaWeights,
        x: &[f32],
        past: usize,
        kv: [&[f32]; 2],
        tokens: &[usize],
    ) -> Result<Vec<f32>> {
        use crate::step::testing::{floats, times};
        let qg = times(x, &floats(s, &*w.q)?, H);
        let norm = floats(s, &*w.qn)?;
        let mut core = Vec::with_capacity(4096);
        for (h, qg) in qg.chunks(512).enumerate() {
            let (q, gate) = qg.split_at(256);
            let mean = q.iter().map(|v| v * v).sum::<f32>() / 256.;
            let scale = 1. / (mean + 1e-6).sqrt();
            let q: Vec<f32> = q
                .iter()
                .zip(&norm)
                .map(|(q, w)| q * scale * (1. + w))
                .collect();
            // Pairs (i, i + 32) of the first 64 turn by an angle that falls with i.
            let mut turned = q.clone();
            for i in 0..32 {
                let (sin, cos) = (past as f32 / 1e7f32.powf(i as f32 / 32.)).sin_cos();
                turned[i] = q[i] * cos - q[i + 32] * sin;
                turned[i + 32] = q[i + 32] * cos + q[i] * sin;
            }
            // Eight heads share the keys and the values of one.
            let of = |all: &'_ [f32], token: usize| {
                let at = token * 512 + h / 8 * 256;
                all[at..at + 256].to_vec()
            };
            let score = |&t: &usize| -> f32 {
                let dot: f32 = of(kv[0], t).iter().zip(&turned).map(|(k, q)| k * q).sum();
                (dot / 16.).exp()
            };
            let scores: Vec<f32> = tokens.iter().map(score).collect();
            let sum: f32 = scores.iter().sum();
            let mut out = vec![0f32; 256];
            for (&t, p) in tokens.iter().zip(&scores) {
                for (out, v) in out.iter_mut().zip(of(kv[1], t)) {
                    *out += p / sum * v;
                }
            }
            core.extend(out.iter().zip(gate).map(|(v, g)| v / (1. + (-g).exp())));
        }
        Ok(times(&core, &floats(s, &*w.o)?, 4096))
    }

    /// DeltaNet weights of noise.
    pub fn delta(s: &Arc<CudaStream>, seed: u64) -> Result<DeltaWeights> {
        let w = |len: usize, at: u64| noise(s, len, seed + at).map(Weight::from);
        Ok(DeltaWeights {
            qkv: w(8192 * H, 11)?,
            z: w(4096 * H, 12)?,
            a: w(32 * H, 13)?,
            b: w(32 * H, 14)?,
            conv: w(CONV, 15)?,
            log_a: w(32, 16)?,
            bias: w(32, 17)?,
            norm: w(128, 18)?,
            out: w(4096 * H, 19)?,
        })
    }
}

mod format_replay;
#[cfg(test)]
mod format_tests;
#[cfg(test)]
mod long_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::StepInput;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;

    struct Device {
        stream: Arc<CudaStream>,
        module: Arc<CudaModule>,
    }
    fn device() -> Result<Device> {
        let ctx = CudaContext::new(0)?;
        Ok(Device {
            stream: ctx.new_stream()?,
            module: attention_module(&ctx, &BF16, 0)?,
        })
    }

    #[test]
    fn positions_and_kv_layout_continue_at_decode() {
        let (cos, sin) = rotary(0, 6, 1e7);
        let (c, s) = rotary(5, 1, 1e7);
        assert_eq!(&cos[320..], c);
        assert_eq!(&sin[320..], s);
        assert_eq!(&sin[..64], &[0; 64]);
        assert_eq!(&cos[..64], &[bf(1.); 64]);
        let input: Vec<_> = (0..6u16).flat_map(|i| [i; 256]).collect();
        let by_head: Vec<_> = [0u16, 2, 4, 1, 3, 5]
            .into_iter()
            .flat_map(|i| [i; 256])
            .collect();
        assert_eq!(kv_new(&input, 1, 2), reference_kv(&by_head, 1, 2).unwrap());
    }

    /// The tables as they were made before images were read, kept here as they were: the text
    /// alone, one position per row.
    fn rotary_before_images(start: usize, n: usize, theta: f32) -> (Vec<u16>, Vec<u16>) {
        let mut cos = vec![0u16; n * 64];
        let mut sin = vec![0u16; n * 64];
        let freq: [f32; 32] = std::array::from_fn(|i| 1. / theta.powf(i as f32 / 32.));
        for (idx, pos) in (start..start + n).enumerate() {
            let base = idx * 64;
            for rep in 0..2 {
                let row = base + rep * 32;
                for (i, &inv) in freq.iter().enumerate() {
                    let (s, c) = (pos as f32 * inv).sin_cos();
                    cos[row + i] = f32_to_bf16_rne(c);
                    sin[row + i] = f32_to_bf16_rne(s);
                }
            }
        }
        (cos, sin)
    }

    /// Without images every way to the tables gives those of before, bit for bit, at the start,
    /// around chunks and far out.
    #[test]
    fn tables_without_images_are_those_of_before() {
        let theta = 1e7;
        let starts = [
            0, 1, 3, 2047, 2048, 4095, 65_535, 100_003, 262_143, 1_048_000,
        ];
        for (start, n) in starts.into_iter().flat_map(|s| [(s, 1), (s, 5), (s, 2049)]) {
            let before = rotary_before_images(start, n, theta);
            assert_eq!(rotary(start, n, theta), before, "rotary at {start}");
            let at = crate::prompt_image::positions(&[], start, n);
            assert_eq!(rotary_at(&at, theta), before, "rotary_at at {start}");
            // What `stage` uploads, with room behind as in its pinned buffer.
            let mut bytes = vec![0u8; n * 128 * 2 + 10];
            fill_rope_bytes(&at, theta, &mut bytes);
            let words: Vec<u16> = bytes[..n * 128 * 2]
                .chunks(2)
                .map(|w| u16::from_ne_bytes([w[0], w[1]]))
                .collect();
            assert_eq!(words, [before.0, before.1].concat(), "bytes at {start}");
        }
        for pos in [0, 7, 2048, 262_143] {
            assert_eq!(rotary(pos, 1, theta), rotary_at(&[[pos; 3]], theta));
        }
    }

    #[test]
    fn each_frequency_turns_by_the_axis_of_the_reference() {
        // `recomposition_frequencies` with `mrope_section` [11, 11, 10]: T keeps what H and W do
        // not overwrite, H takes `slice(1, 33, 3)`, W `slice(2, 30, 3)`.
        let mut want = [0; 32];
        for i in (1..33).step_by(3) {
            want[i] = 1;
        }
        for i in (2..30).step_by(3) {
            want[i] = 2;
        }
        let got: [usize; 32] = std::array::from_fn(rotary_axis);
        assert_eq!(got, want);
        assert_eq!(got.iter().filter(|&&a| a == 0).count(), 11);
        assert_eq!(got.iter().filter(|&&a| a == 1).count(), 11);
        assert_eq!(got.iter().filter(|&&a| a == 2).count(), 10);
        // Each axis turns its own frequencies only, in both halves of the row.
        let (t, h, w) = (
            rotary_at(&[[7, 0, 0]], 1e7),
            rotary_at(&[[0, 7, 0]], 1e7),
            rotary_at(&[[0, 0, 7]], 1e7),
        );
        let all = rotary_at(&[[7; 3]], 1e7);
        for i in 0..64 {
            let axis = rotary_axis(i % 32);
            let one = [&t, &h, &w][axis];
            assert_eq!((one.0[i], one.1[i]), (all.0[i], all.1[i]), "{i}");
            for (other, table) in [&t, &h, &w].into_iter().enumerate() {
                if other != axis {
                    assert_eq!((table.0[i], table.1[i]), (bf(1.), 0), "{i}");
                }
            }
        }
    }

    #[test]
    fn index_sets_ignore_order_but_reject_duplicates_and_future_tokens() {
        let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let valid = [0, 1, -1, -1, -1, -1, -1];
        assert!(check_picks(&valid, &bytes(&[1, 0, -1, -1, -1, -1, -1]), 1, 1, 4).is_ok());
        for id in [0, 2, -2] {
            let mut bad = valid;
            bad[1] = id;
            assert!(check_picks(&bad, &bytes(&bad), 1, 1, 4).is_err());
        }
    }

    #[test]
    fn swaps_are_measured_from_the_cut_and_broken_selections_rejected() {
        // Budget 8 is two groups. Query 13 sees three whole groups and tokens 12 and 13.
        let row = |groups: [i32; 2]| -> Vec<i32> {
            let picks = groups.into_iter().flat_map(|g| g * 4..g * 4 + 4);
            picks.chain([12, 13, -1]).collect()
        };
        let scores = [4.0f32, 2.0, 1.5];
        let run = |got: &[i32]| swapped_groups(got, &row([0, 1]), &scores, 13, 8);
        assert_eq!(run(&row([1, 0])).unwrap(), (0, 0.0));
        assert_eq!(run(&row([0, 2])).unwrap(), (1, 0.125));
        assert_eq!(run(&row([2, 1])).unwrap(), (1, 0.5));
        assert!(run(&row([0, 0])).is_err());
        assert!(run(&row([0, 3])).is_err());
        for at in [0, 8, 9] {
            let mut bad = row([0, 1]);
            bad[at] = -1;
            assert!(run(&bad).is_err(), "{at}");
        }
    }

    #[test]
    fn a_step_over_more_groups_than_the_selection_reads_is_refused() {
        let stride = |past: usize| Regime::of([40, past], 2048, true).stride;
        // The last position whose complete groups the selection still holds, and the next one.
        let past = MOST_GROUPS * 4 + 2;
        assert_eq!(stride(past), MOST_GROUPS);
        assert!(check_groups(stride(past)).is_ok());
        assert!(check_groups(stride(0)).is_ok());
        let why = check_groups(stride(past + 1)).unwrap_err().to_string();
        assert!(why.contains(&format!("{MOST_GROUPS} at most")), "{why}");
    }

    #[test]
    fn the_scores_of_a_prompt_stay_in_128_mib() {
        assert!((1..=65_536).step_by(97).all(|g| score_tile(g) == 512));
        let edges = [65_536, 65_537, 131_072, 131_073, MOST_GROUPS];
        assert_eq!(edges.map(score_tile), [512, 256, 256, 128, 128]);
        let bytes = |groups| score_tile(groups) * groups * 4;
        assert!(edges.map(bytes).iter().all(|&b| b <= SCORE_BYTES));
        assert_eq!([bytes(65_536), bytes(MOST_GROUPS)], [SCORE_BYTES; 2]);
        // So no context past the default asks for a larger workspace.
        assert_eq!(score_bytes(131_072), SCORE_BYTES / 2);
        for positions in [262_144, 262_148, 524_288, 700_000, MAX_POS] {
            assert_eq!(score_bytes(positions), SCORE_BYTES, "{positions}");
        }
    }

    #[test]
    fn the_selection_takes_room_for_a_second_level_past_65536_groups_only() {
        let of = |stride| (slices(stride), merged_parts(stride), best_len(stride));
        for stride in [0, 1024, 2048, 4096, 8192] {
            assert_eq!(of(stride), (0, 0, 0), "{stride}");
        }
        assert_eq!(of(16_384), (4, 0, 4096));
        assert_eq!(of(32_768), (8, 0, 8192));
        assert_eq!(of(65_536), (16, 0, 16_384));
        // The last block reads 256 lanes of 8 and of 16 items.
        assert_eq!(of(131_072), (32, 4, 36_864));
        assert_eq!(of(262_144), (64, 8, 73_728));
    }

    #[test]
    fn state_error_keeps_fp32_precision() {
        let d = diff_f32(&[1.00001], &[1.]).unwrap();
        assert!(d.rel_l2 > 0. && d.rel_l2 < 0.00002);
        assert!(diff_f32(&[f32::NAN], &[0.]).is_err());
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn selection_preserves_slot_order_and_breaks_ties_by_group_id() -> Result<()> {
        let gpu = device()?;
        let s = &gpu.stream;
        // A single positive coordinate makes the score exactly the integer below.
        // Repeated scores test both eviction order and equal-score rejection.
        let mut q = vec![0u16; 512];
        q[0] = bf(1.);
        let query = s.clone_htod(&q)?;
        let rank = |i: usize| ((i * 7919 + i / 73) % 199) as u32;
        // As many groups as its 16 bits tell apart.
        const GROUPS: usize = 1 << 16;
        let mut data = vec![0u16; GROUPS * 128];
        for (i, row) in data.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            row[0] = bf(rank(i) as f32);
        }
        let keys = s.clone_htod(&data)?;
        for (keep, groups) in [(1, 257), (117, 417), (512, 513), (512, GROUPS)] {
            let mut slots: Vec<_> = (0..keep).collect();
            for g in keep..groups {
                let slot = slots
                    .iter_mut()
                    .min_by_key(|&&mut i| (rank(i), std::cmp::Reverse(i)))
                    .unwrap();
                if rank(g) > rank(*slot) {
                    *slot = g;
                }
            }
            let past = (4 * groups - 1) as i32;
            let budget = (4 * keep) as i32;
            let mut picks = s.alloc_zeros::<i32>(keep * 4 + 3)?;
            let select_fn = gpu.module.load_function("select_groups")?;
            launch!(
                gpu.stream, &select_fn, 1, 1, 256, &query, &keys, &mut picks, &past, &budget
            );
            let expected: Vec<_> = slots
                .into_iter()
                .flat_map(|i| (4 * i) as i32..(4 * i + 4) as i32)
                .chain([-1; 3])
                .collect();
            assert_eq!(s.clone_dtoh(&picks)?, expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn qsa_over_budget_drops_weak_group_keeps_tail() -> Result<()> {
        let gpu = device()?;
        let s = &gpu.stream;
        // 513 complete groups and three tail tokens. Make group 17 weaker
        // than all others, including the final complete group.
        let past = 2054i32;
        let budget = 2048i32;
        let query = s.clone_htod(&[bf(1.); 512])?;
        let mut packed = vec![bf(1.); 514 * 128];
        packed[17 * 128..18 * 128].fill(bf(-1.));
        let keys = s.clone_htod(&packed)?;
        let mut picks = s.alloc_zeros::<i32>(2051)?;
        let select_fn = gpu.module.load_function("select_groups")?;
        launch!(
            gpu.stream, &select_fn, 1, 1, 256, &query, &keys, &mut picks, &past, &budget
        );
        let mut got = s.clone_dtoh(&picks)?;
        assert_eq!(&got[2048..], &[2052, 2053, 2054]);
        got.sort_unstable();
        assert_eq!(
            got,
            (0..2055)
                .filter(|id| !(68..72).contains(id))
                .collect::<Vec<_>>()
        );
        // Uniform attention. Values in the discarded group must not affect output.
        let q = s.alloc_zeros::<u16>(4096)?;
        let k = s.alloc_zeros::<u16>(2055 * 512)?;
        let mut values = vec![bf(2.); 2055 * 512];
        values[68 * 512..72 * 512].fill(bf(4096.));
        let v = s.clone_htod(&values)?;
        let gate = s.alloc_zeros::<u16>(8192)?;
        let mut out = s.alloc_zeros::<u16>(4096)?;
        let sparse_fn = gpu.module.load_function("sparse_attention")?;
        launch!(
            gpu.stream, &sparse_fn, 1, 16, 256, &q, &k, &v, &gate, &picks, &mut out, &past, &budget
        );
        assert_eq!(s.clone_dtoh(&out)?, vec![bf(1.); 4096]);
        Ok(())
    }

    /// Two paged sessions take turns over recycled pages full of NaN, then of large numbers. Each must match a
    /// contiguous cache that never had a neighbour, across the page boundary at 2,048 tokens.
    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn paged_sessions_match_contiguous_caches_bit_exact() -> Result<()> {
        use crate::kv::{PagedKv, layout};
        use sha2::{Digest, Sha256};

        let ctx = CudaContext::new(0)?;
        // SAFETY: this test uses one stream, as the runtime does.
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
        );
        let config = rllm_checkpoint::qwen4::Config::parse(&std::fs::read(path)?)?;
        let mut t = config.text_config;
        // The fixture leaves out what planning does not need.
        t.indexer_budget = Some(2048);
        t.output_gate_type = Some("sigmoid".into());
        t.hidden_act = Some("silu".into());
        t.rms_norm_eps = Some(1e-6);
        t.rope_parameters.rope_theta = Some(1e7);
        // Small pseudo-random values, different for every seed.
        let noise = |len: usize, seed: u64| -> Result<CudaSlice<u16>> {
            let mut x = seed * 0x9e37_79b9 + 1;
            let host: Vec<_> = (0..len)
                .map(|_| {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    bf((x >> 40) as f32 / (1u32 << 23) as f32 - 1.)
                })
                .collect();
            Ok(s.clone_htod(&host)?)
        };
        let w = QsaWeights {
            q: noise(8192 * H, 1)?.into(),
            k: noise(512 * H, 2)?.into(),
            v: noise(512 * H, 3)?.into(),
            o: noise(4096 * H, 4)?.into(),
            qn: noise(256, 5)?.into(),
            kn: noise(256, 6)?.into(),
            index: noise(640 * H, 7)?.into(),
            iqn: noise(128, 8)?.into(),
            ikn: noise(128, 9)?.into(),
        };
        let mut ops = AttentionOps::new(s.clone(), &t)?;
        // One attention layer is enough, and it must be the only one in the layout.
        t.layer_types = vec![LayerType::FullAttention];
        let capacity = 4200;
        let layout = layout(&t, capacity as u64, &BF16)?;
        let pages = 2 * layout.pages(capacity as u64);
        let kv = PagedKv::new(&s, &BF16, layout, 2, pages)?;

        // Ends and starts inside a group of four, then single tokens.
        let chunks = [2046usize, 5, 2047, 1, 1, 1, 1, 1, 2];
        for (round, pattern) in [0x7fc0_7fc0, 0x4640_4640].into_iter().enumerate() {
            kv.poison(Some(pattern));
            let open = || -> Result<_> {
                let pages = kv.open(capacity)?;
                let cache = ops.qsa_cache_paged(capacity, 0, &pages)?;
                Ok((pages, cache))
            };
            let mut paged = [open()?, open()?];
            let mut alone = [ops.qsa_cache(capacity)?, ops.qsa_cache(capacity)?];
            for (step, &n) in chunks.iter().enumerate() {
                for i in 0..2 {
                    let x = noise(n * H, (100 + 100 * round + 10 * step + i) as u64)?;
                    let (pages, cache) = &mut paged[i];
                    pages.grow(cache.past() + n)?;
                    let (got, got_picks) = ops.qsa(&x, &w, cache)?;
                    let (want, want_picks) = ops.qsa(&x, &w, &mut alone[i])?;
                    let want = s.clone_dtoh(&*want)?;
                    assert!(want.iter().all(|v| v & 0x7f80 != 0x7f80), "not finite");
                    assert!(want.iter().any(|v| v & 0x7fff != 0), "all zero");
                    assert!(s.clone_dtoh(&*got)? == want, "output {round} {step} {i}");
                    assert!(s.clone_dtoh(&*got_picks)? == s.clone_dtoh(&*want_picks)?);
                }
            }
            for ((_, paged), alone) in paged.iter().zip(&alone) {
                let (mut a, mut b) = (Sha256::new(), Sha256::new());
                paged.digest(&s, &mut a)?;
                alone.digest(&s, &mut b)?;
                assert_eq!(a.finalize(), b.finalize());
            }
            assert!(kv.pages()[0] > 0);
            // An error from elsewhere must neither keep the pages nor get lost.
            let code = cudarc::driver::sys::CUresult::CUDA_ERROR_INVALID_VALUE;
            ctx.record_err(code.result());
            drop(paged);
            assert_eq!(kv.pages()[..2], [0, 0]);
            assert!(ctx.check_err().is_err());
        }
        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn delta_scan_resumes_from_real_state() -> Result<()> {
        let gpu = device()?;
        let s = &gpu.stream;
        let mut data = vec![0u16; 8192];
        data[0] = bf(1.);
        data[2048] = bf(1.);
        data[4096] = bf(2.);
        let x = s.clone_htod(&data)?;
        let zeros = s.alloc_zeros::<u16>(32)?;
        let mut state = s.alloc_zeros::<f32>(STATE)?;
        let mut out = s.alloc_zeros::<u16>(4096)?;
        let n = 1i32;
        // beta=decay=1/2. First update gives 1, second gives 1/2 + 3/4.
        let delta_fn = gpu.module.load_function("delta_scan")?;
        for expected in [1., 1.25] {
            launch!(
                gpu.stream, &delta_fn, 32, 1, 128, &x, &zeros, &zeros, &zeros, &zeros, &mut state,
                &mut out, &n
            );
            let mem = s.clone_dtoh(&state)?;
            assert!((mem[0] - expected).abs() < 1e-5);
            assert!(mem[1..].iter().all(|&x| x == 0.));
            assert_eq!(s.clone_dtoh(&out)?[0], bf(expected / 128f32.sqrt()));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn parallel_select_groups_and_delta_prep_match_original_bit_exact() -> Result<()> {
        let gpu = device()?;
        let s = &gpu.stream;

        // 1. Multi-query selection crossing and exceeding the QSA budget, plus a long
        // 16K-group scan with many empty-ballot batches and non-uniform sparse_attention.
        let budget = 2048i32;
        let select_fn = gpu.module.load_function("select_groups")?;
        let score_fn = gpu.module.load_function("score_qsa_groups")?;
        let from_scores_fn = gpu.module.load_function("select_groups_from_scores")?;
        let mut last_picks = None;
        let mut last_keys_len = 0usize;
        for (past, n) in [
            (2045i32, 13usize),
            (16_383i32, 9usize),
            (262_100i32, 11usize),
        ] {
            let max_groups = (past as usize + n) / 4;
            let query_host: Vec<u16> = (0..n * 512)
                .map(|i| bf(((i % 37) as f32 - 18.0) * 0.05))
                .collect();
            let mut keys_host: Vec<u16> = (0..(max_groups + 1) * 128)
                .map(|i| bf(((i * 7 % 41) as f32 - 20.0) * 0.05))
                .collect();
            if past > 10_000 {
                // Make the first 512 groups beat most later groups and inject ties at boundary.
                for g in 0..512 {
                    keys_host[g * 128] = bf(10.0);
                }
                for g in 508..520 {
                    keys_host[g * 128] = bf(5.0);
                }
            }
            let query = s.clone_htod(&query_host)?;
            let keys = s.clone_htod(&keys_host)?;
            let mut picks_ref = s.alloc_zeros::<i32>(n * (budget as usize + 3))?;
            let mut picks_new = s.alloc_zeros::<i32>(n * (budget as usize + 3))?;
            launch!(
                gpu.stream,
                &select_fn,
                n,
                1,
                256,
                &query,
                &keys,
                &mut picks_ref,
                &past,
                &budget
            );
            let mut scores = s.alloc_zeros::<f32>(n * max_groups)?;
            let n_i32 = n as i32;
            let mg_i32 = max_groups as i32;
            launch!(
                gpu.stream,
                &score_fn,
                max_groups.div_ceil(64),
                n.div_ceil(16),
                256,
                &query,
                &keys,
                &mut scores,
                &past,
                &n_i32,
                &mg_i32
            );
            launch!(
                gpu.stream,
                &from_scores_fn,
                n,
                1,
                256,
                &scores,
                &mut picks_new,
                &past,
                &budget,
                &mg_i32
            );
            let got = s.clone_dtoh(&picks_new)?;
            let want = s.clone_dtoh(&picks_ref)?;
            let stride = budget as usize + 3;
            for q_idx in 0..n {
                let gr = &got[q_idx * stride..(q_idx + 1) * stride];
                let wr = &want[q_idx * stride..(q_idx + 1) * stride];
                assert_eq!(&gr[budget as usize..], &wr[budget as usize..]);
                let mut g_head: Vec<i32> = gr[..budget as usize]
                    .iter()
                    .copied()
                    .filter(|&v| v >= 0)
                    .collect();
                let mut w_head: Vec<i32> = wr[..budget as usize]
                    .iter()
                    .copied()
                    .filter(|&v| v >= 0)
                    .collect();
                assert!(g_head.windows(2).all(|w| w[0] < w[1]));
                g_head.sort_unstable();
                w_head.sort_unstable();
                assert_eq!(
                    g_head, w_head,
                    "selection mismatch at past={past} q={q_idx}"
                );
            }
            if past < 20_000 {
                last_keys_len = past as usize + n;
                last_picks = Some((picks_new, past, n));
            }
        }
        if let Some((picks, past, n)) = last_picks {
            let q_host: Vec<u16> = (0..n * 4096)
                .map(|i| bf(((i * 3 % 19) as f32 - 9.0) * 0.05))
                .collect();
            let kv_host: Vec<u16> = (0..last_keys_len * 512)
                .map(|i| bf(((i * 11 % 23) as f32 - 11.0) * 0.04))
                .collect();
            let qg_host: Vec<u16> = (0..n * 8192)
                .map(|i| bf(((i * 5 % 17) as f32 - 8.0) * 0.1))
                .collect();
            let q = s.clone_htod(&q_host)?;
            let k = s.clone_htod(&kv_host)?;
            let v = s.clone_htod(&kv_host)?;
            let qg = s.clone_htod(&qg_host)?;
            let mut out_ref = s.alloc_zeros::<u16>(n * 4096)?;
            let mut out_gqa = s.alloc_zeros::<u16>(n * 4096)?;
            let sparse_fn = gpu.module.load_function("sparse_attention")?;
            let sparse_gqa_fn = gpu.module.load_function("sparse_attention_gqa")?;
            let sparse_split_fn = gpu.module.load_function("sparse_attention_gqa_split")?;
            let sparse_reduce_fn = gpu.module.load_function("sparse_attention_gqa_reduce")?;
            launch!(
                gpu.stream,
                &sparse_fn,
                n,
                16,
                256,
                &q,
                &k,
                &v,
                &qg,
                &picks,
                &mut out_ref,
                &past,
                &budget
            );
            launch!(
                gpu.stream,
                &sparse_gqa_fn,
                n,
                2,
                256,
                &q,
                &k,
                &v,
                &qg,
                &picks,
                &mut out_gqa,
                &past,
                &budget
            );
            let ref_host = s.clone_dtoh(&out_ref)?;
            let gqa_host = s.clone_dtoh(&out_gqa)?;
            let d_gqa = crate::replay::diff_bf16(&gqa_host, &ref_host)?;
            assert!(d_gqa.rel_l2 < 1e-4, "gqa diff={d_gqa:?}");
            let mut part_m = s.alloc_zeros::<f32>(2 * 16 * 8)?;
            let mut part_l = s.alloc_zeros::<f32>(2 * 16 * 8)?;
            let mut part_acc = s.alloc_zeros::<f32>(2 * 16 * 8 * 256)?;
            let mut out_split = s.alloc_zeros::<u16>(4096)?;
            launch!(
                gpu.stream,
                &sparse_split_fn,
                16,
                2,
                256,
                &q,
                &k,
                &v,
                &picks,
                &mut part_m,
                &mut part_l,
                &mut part_acc,
                &past,
                &budget
            );
            launch!(
                gpu.stream,
                &sparse_reduce_fn,
                16,
                1,
                256,
                &qg,
                &part_m,
                &part_l,
                &part_acc,
                &mut out_split
            );
            let d_split = crate::replay::diff_bf16(&s.clone_dtoh(&out_split)?, &ref_host[..4096])?;
            assert!(d_split.rel_l2 < 1e-4, "gqa split diff={d_split:?}");
        }

        // 2. Multi-token DeltaNet prep + scan vs original delta_scan.
        let tokens = 17usize;
        let qkv_host: Vec<u16> = (0..tokens * 8192)
            .map(|i| bf(((i * 13 % 29) as f32 - 14.0) * 0.125))
            .collect();
        let a_host: Vec<u16> = (0..tokens * 32)
            .map(|i| bf(((i % 19) as f32 - 9.0) * 0.25))
            .collect();
        let b_host: Vec<u16> = (0..tokens * 32)
            .map(|i| bf(((i * 5 % 17) as f32 - 8.0) * 0.25))
            .collect();
        let log_a_host: Vec<u16> = (0..32).map(|i| bf(-0.5 + (i as f32) * 0.02)).collect();
        let bias_host: Vec<u16> = (0..32).map(|i| bf(0.1 * ((i % 5) as f32 - 2.0))).collect();
        let qkv = s.clone_htod(&qkv_host)?;
        let a = s.clone_htod(&a_host)?;
        let beta = s.clone_htod(&b_host)?;
        let log_a = s.clone_htod(&log_a_host)?;
        let bias = s.clone_htod(&bias_host)?;
        let mut state_ref = s.alloc_zeros::<f32>(STATE)?;
        let mut state_new = s.alloc_zeros::<f32>(STATE)?;
        let mut out_ref = s.alloc_zeros::<u16>(tokens * 4096)?;
        let mut out_new = s.alloc_zeros::<u16>(tokens * 4096)?;
        let mut q_norm = s.alloc_zeros::<f32>(tokens * 2048)?;
        let mut k_norm = s.alloc_zeros::<f32>(tokens * 2048)?;
        let mut decay = s.alloc_zeros::<f32>(tokens * 32)?;
        let mut rate = s.alloc_zeros::<f32>(tokens * 32)?;
        let n_tok = tokens as i32;
        let delta_fn = gpu.module.load_function("delta_scan")?;
        let prep_fn = gpu.module.load_function("delta_prep")?;
        let prep_qk_fn = gpu.module.load_function("delta_prep_qk")?;
        let conv_parallel_fn = gpu.module.load_function("delta_conv_parallel")?;
        let conv_prep_qk_fn = gpu.module.load_function("delta_conv_and_prep_qk")?;
        let prepped_fn = gpu.module.load_function("delta_scan_prepped")?;
        let wy1_fn = gpu.module.load_function("delta_wy_phase1_fp32")?;
        for (kname, kf) in [
            ("delta_prep_qk", &prep_qk_fn),
            ("delta_conv_and_prep_qk", &conv_prep_qk_fn),
            ("delta_wy_phase1_fp32", &wy1_fn),
        ] {
            assert_eq!(
                kf.get_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
                )?,
                0,
                "{kname} spilled to local memory"
            );
        }
        launch!(
            gpu.stream,
            &delta_fn,
            32,
            1,
            128,
            &qkv,
            &a,
            &beta,
            &log_a,
            &bias,
            &mut state_ref,
            &mut out_ref,
            &n_tok
        );
        launch!(
            gpu.stream,
            &prep_fn,
            tokens.div_ceil(4),
            16,
            128,
            &qkv,
            &a,
            &beta,
            &log_a,
            &bias,
            &mut q_norm,
            &mut k_norm,
            &mut decay,
            &mut rate,
            &n_tok
        );
        let mut q_norm_qk = s.alloc_zeros::<f32>(tokens * 2048)?;
        let mut k_norm_qk = s.alloc_zeros::<f32>(tokens * 2048)?;
        launch!(
            gpu.stream,
            &prep_qk_fn,
            tokens.div_ceil(8),
            16,
            256,
            &qkv,
            &mut q_norm_qk,
            &mut k_norm_qk,
            &n_tok
        );
        assert_eq!(
            s.clone_dtoh(&q_norm_qk)?,
            s.clone_dtoh(&q_norm)?,
            "delta_prep_qk q_norm mismatch"
        );
        assert_eq!(
            s.clone_dtoh(&k_norm_qk)?,
            s.clone_dtoh(&k_norm)?,
            "delta_prep_qk k_norm mismatch"
        );
        launch!(
            gpu.stream,
            &prepped_fn,
            32,
            4,
            32,
            &qkv,
            &q_norm,
            &k_norm,
            &decay,
            &rate,
            &mut state_new,
            &mut out_new,
            &n_tok
        );
        assert_eq!(s.clone_dtoh(&out_new)?, s.clone_dtoh(&out_ref)?);
        assert_eq!(s.clone_dtoh(&state_new)?, s.clone_dtoh(&state_ref)?);

        // 3. Wave 6G/6H kernels: delta_step_one bit-exactness, delta_step_one_fast accuracy & 0-spill,
        //    delta_wy_phase1_fp32 + phase2 at T=513 and T=2048,
        //    score_qsa_groups_mma, sparse_attention_gqa_mma, qsa_prep_fused, qsa_index_fused.
        let step1_fn = gpu.module.load_function("delta_step_one")?;
        let step1_fast_fn = gpu.module.load_function("delta_step_one_fast")?;
        let wy1_fn = gpu.module.load_function("delta_wy_phase1_fp32")?;
        let wy2_fn = gpu.module.load_function("delta_wy_phase2_fp32")?;
        let one = 1i32;
        let mut s_ref1 = s.clone_htod(&vec![0.125f32; STATE])?;
        let mut s_new1 = s_ref1.clone();
        let mut s_fast1 = s_ref1.clone();
        let mut o_ref1 = s.alloc_zeros::<u16>(4096)?;
        let mut o_new1 = s.alloc_zeros::<u16>(4096)?;
        let mut o_fast1 = s.alloc_zeros::<u16>(4096)?;
        launch!(
            gpu.stream,
            &delta_fn,
            32,
            1,
            128,
            &qkv,
            &a,
            &beta,
            &log_a,
            &bias,
            &mut s_ref1,
            &mut o_ref1,
            &one
        );
        launch!(
            gpu.stream,
            &step1_fn,
            32,
            4,
            32,
            &qkv,
            &a,
            &beta,
            &log_a,
            &bias,
            &mut s_new1,
            &mut o_new1
        );
        assert_eq!(s.clone_dtoh(&o_new1)?, s.clone_dtoh(&o_ref1)?);
        assert_eq!(s.clone_dtoh(&s_new1)?, s.clone_dtoh(&s_ref1)?);
        launch!(
            gpu.stream,
            &step1_fast_fn,
            32,
            4,
            128,
            &qkv,
            &a,
            &beta,
            &log_a,
            &bias,
            &mut s_fast1,
            &mut o_fast1
        );
        let d_fast1 = crate::replay::diff_bf16(&s.clone_dtoh(&o_fast1)?, &s.clone_dtoh(&o_ref1)?)?;
        assert!(
            d_fast1.rel_l2 < 1e-5,
            "delta_step_one_fast out diff={d_fast1:?}"
        );
        {
            let h_sf = s.clone_dtoh(&s_fast1)?;
            let h_sr = s.clone_dtoh(&s_ref1)?;
            let mut num = 0f64;
            let mut den = 0f64;
            for (av, bv) in h_sf.iter().zip(h_sr.iter()) {
                let d = f64::from(*av - *bv);
                num += d * d;
                den += f64::from(*bv) * f64::from(*bv);
            }
            let s_rel = (num / den.max(1e-12)).sqrt();
            assert!(s_rel < 1e-5, "delta_step_one_fast state rel_l2={s_rel}");
        }
        assert_eq!(
            step1_fast_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "delta_step_one_fast spilled to local memory"
        );
        assert_eq!(
            gpu.module
                .load_function("sparse_attention_gqa_reduce")?
                .get_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
                )?,
            0,
            "sparse_attention_gqa_reduce spilled to local memory"
        );

        // delta_wy_phase1_fp32 + delta_wy_phase2_fp32 at T=513 and T=2048 including extreme `a` decay steps.
        assert_eq!(
            wy1_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "delta_wy_phase1_fp32 spilled to local memory"
        );
        assert_eq!(
            wy2_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "delta_wy_phase2_fp32 spilled to local memory"
        );
        assert_eq!(
            gpu.module
                .load_function("sparse_attention_gqa_mma")?
                .get_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
                )?,
            0,
            "sparse_attention_gqa_mma spilled to local memory"
        );
        for t_big in [513usize, 2048usize] {
            let qkv_big: Vec<u16> = (0..t_big * 8192)
                .map(|i| bf(((i * 7 % 29) as f32 - 14.0) * 0.125))
                .collect();
            let a_big: Vec<u16> = (0..t_big * 32)
                .map(|i| {
                    if (i / 32) == 37 || (i / 32) == 199 {
                        bf(-1000.0)
                    } else if (i / 32) == 63 {
                        bf(20.0)
                    } else {
                        bf(((i % 19) as f32 - 9.0) * 0.25)
                    }
                })
                .collect();
            let b_big: Vec<u16> = (0..t_big * 32)
                .map(|i| bf(((i * 5 % 17) as f32 - 8.0) * 0.25))
                .collect();
            let d_qkv_big = s.clone_htod(&qkv_big)?;
            let d_a_big = s.clone_htod(&a_big)?;
            let d_b_big = s.clone_htod(&b_big)?;
            let mut qn_big = s.alloc_zeros::<f32>(t_big * 2048)?;
            let mut kn_big = s.alloc_zeros::<f32>(t_big * 2048)?;
            let mut dec_big = s.alloc_zeros::<f32>(t_big * 32)?;
            let mut rt_big = s.alloc_zeros::<f32>(t_big * 32)?;
            let mut s_prepped_ref = s.clone_htod(&vec![0.05f32; STATE])?;
            let mut s_wy = s_prepped_ref.clone();
            let mut o_prepped_ref = s.alloc_zeros::<u16>(t_big * 4096)?;
            let mut o_wy = s.alloc_zeros::<u16>(t_big * 4096)?;
            let t_big_i32 = t_big as i32;
            let num_chunks = t_big.div_ceil(64);
            let num_chunks_i32 = num_chunks as i32;
            let v_stride_8192 = 8192i32;
            let vec_elems = 32 * num_chunks * 64 * 128;
            let mut wy_nv = s.alloc_zeros::<f32>(vec_elems)?;
            let mut wy_kc = s.alloc_zeros::<f32>(vec_elems)?;
            let mut wy_intra = s.alloc_zeros::<f32>(32 * num_chunks * 64 * 64)?;
            let mut wy_exp_cum = s.alloc_zeros::<f32>(32 * num_chunks * 64)?;
            let mut wy_end_scale = s.alloc_zeros::<f32>(32 * num_chunks * 64)?;
            let mut wy_cdec = s.alloc_zeros::<f32>(32 * num_chunks)?;
            launch!(
                gpu.stream,
                &prep_fn,
                t_big.div_ceil(4),
                16,
                128,
                &d_qkv_big,
                &d_a_big,
                &d_b_big,
                &log_a,
                &bias,
                &mut qn_big,
                &mut kn_big,
                &mut dec_big,
                &mut rt_big,
                &t_big_i32
            );
            launch!(
                gpu.stream,
                &prepped_fn,
                32,
                4,
                32,
                &d_qkv_big,
                &qn_big,
                &kn_big,
                &dec_big,
                &rt_big,
                &mut s_prepped_ref,
                &mut o_prepped_ref,
                &t_big_i32
            );
            launch!(
                gpu.stream,
                &wy1_fn,
                num_chunks,
                32,
                256,
                &d_qkv_big,
                &d_a_big,
                &d_b_big,
                &log_a,
                &bias,
                &qn_big,
                &kn_big,
                &mut wy_nv,
                &mut wy_kc,
                &mut wy_intra,
                &mut wy_exp_cum,
                &mut wy_end_scale,
                &mut wy_cdec,
                &t_big_i32,
                &v_stride_8192
            );
            launch!(
                gpu.stream,
                &wy2_fn,
                32,
                4,
                128,
                &qn_big,
                &kn_big,
                &wy_nv,
                &wy_kc,
                &wy_intra,
                &wy_exp_cum,
                &wy_end_scale,
                &wy_cdec,
                &mut s_wy,
                &mut o_wy,
                &t_big_i32,
                &num_chunks_i32
            );
            let d_wy_out =
                crate::replay::diff_bf16(&s.clone_dtoh(&o_wy)?, &s.clone_dtoh(&o_prepped_ref)?)?;
            let h_sc = s.clone_dtoh(&s_wy)?;
            let h_sr = s.clone_dtoh(&s_prepped_ref)?;
            let mut num = 0f64;
            let mut den = 0f64;
            for (a_v, b_v) in h_sc.iter().zip(h_sr.iter()) {
                assert!(a_v.is_finite());
                let d = f64::from(*a_v - *b_v);
                num += d * d;
                den += f64::from(*b_v) * f64::from(*b_v);
            }
            let s_rel = (num / den.max(1e-12)).sqrt();
            assert!(
                d_wy_out.rel_l2 < 1e-4 && d_wy_out.max_abs <= 0.0005,
                "wy out T={t_big} diff={d_wy_out:?}"
            );
            assert!(s_rel < 5e-6, "wy state T={t_big} rel_l2={s_rel}");

            // Verify fused `delta_conv_and_prep_qk` matches separate `delta_conv_parallel` + `delta_prep_qk` bit-for-bit.
            let conv_w_h: Vec<u16> = (0..8192 * 4)
                .map(|i| bf(((i * 11 % 23) as f32 - 11.0) * 0.05))
                .collect();
            let conv_hist_h: Vec<u16> = (0..8192 * 4)
                .map(|i| bf(((i * 13 % 19) as f32 - 9.0) * 0.05))
                .collect();
            let d_cw = s.clone_htod(&conv_w_h)?;
            let d_ch = s.clone_htod(&conv_hist_h)?;
            let mut conv_full = s.alloc_zeros::<u16>(t_big * 8192)?;
            let mut qn_sep = s.alloc_zeros::<f32>(t_big * 2048)?;
            let mut kn_sep = s.alloc_zeros::<f32>(t_big * 2048)?;
            let mut conv_v_fused = s.alloc_zeros::<u16>(t_big * 4096)?;
            let mut qn_fused = s.alloc_zeros::<f32>(t_big * 2048)?;
            let mut kn_fused = s.alloc_zeros::<f32>(t_big * 2048)?;
            launch!(
                gpu.stream,
                &conv_parallel_fn,
                8,
                t_big.div_ceil(32),
                256,
                &d_qkv_big,
                &d_cw,
                &d_ch,
                &mut conv_full,
                &t_big_i32
            );
            launch!(
                gpu.stream,
                &prep_qk_fn,
                t_big.div_ceil(8),
                16,
                256,
                &conv_full,
                &mut qn_sep,
                &mut kn_sep,
                &t_big_i32
            );
            launch!(
                gpu.stream,
                &conv_prep_qk_fn,
                8,
                t_big.div_ceil(32),
                256,
                &d_qkv_big,
                &d_cw,
                &d_ch,
                &mut conv_v_fused,
                &mut qn_fused,
                &mut kn_fused,
                &t_big_i32
            );
            let h_full = s.clone_dtoh(&conv_full)?;
            let h_v_sep: Vec<u16> = h_full
                .as_chunks::<8192>()
                .0
                .iter()
                .flat_map(|row| row[4096..8192].iter().copied())
                .collect();
            assert_eq!(
                s.clone_dtoh(&conv_v_fused)?,
                h_v_sep,
                "delta_conv_and_prep_qk V mismatch T={t_big}"
            );
            assert_eq!(
                s.clone_dtoh(&qn_fused)?,
                s.clone_dtoh(&qn_sep)?,
                "delta_conv_and_prep_qk q_norm mismatch T={t_big}"
            );
            assert_eq!(
                s.clone_dtoh(&kn_fused)?,
                s.clone_dtoh(&kn_sep)?,
                "delta_conv_and_prep_qk k_norm mismatch T={t_big}"
            );
        }

        // score_qsa_groups_mma & sparse_attention_gqa_mma vs FP32 reference kernels.
        let past_m = 4200usize;
        let n_m = 19usize;
        let max_g = (past_m + n_m) / 4;
        let q_m_host: Vec<u16> = (0..n_m * 512)
            .map(|i| bf(((i * 7 % 23) as f32 - 11.0) * 0.1))
            .collect();
        let c_m_host: Vec<u16> = (0..max_g * 128)
            .map(|i| bf(((i * 11 % 19) as f32 - 9.0) * 0.1))
            .collect();
        let d_qm = s.clone_htod(&q_m_host)?;
        let d_cm = s.clone_htod(&c_m_host)?;
        let mut sc_ref = s.alloc_zeros::<f32>(n_m * max_g)?;
        let mut sc_mma = s.alloc_zeros::<f32>(n_m * max_g)?;
        let score_ref_fn = gpu.module.load_function("score_qsa_groups")?;
        let score_mma_fn = gpu.module.load_function("score_qsa_groups_mma")?;
        assert_eq!(
            score_mma_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "score_qsa_groups_mma spilled to local memory"
        );
        let past_mi = past_m as i32;
        let n_mi = n_m as i32;
        let max_gi = max_g as i32;
        launch!(
            gpu.stream,
            &score_ref_fn,
            max_g.div_ceil(64),
            n_m.div_ceil(16),
            256,
            &d_qm,
            &d_cm,
            &mut sc_ref,
            &past_mi,
            &n_mi,
            &max_gi
        );
        launch!(
            gpu.stream,
            &score_mma_fn,
            max_g.div_ceil(64),
            n_m.div_ceil(64),
            256,
            &d_qm,
            &d_cm,
            &mut sc_mma,
            &past_mi,
            &n_mi,
            &max_gi
        );
        let h_scr = s.clone_dtoh(&sc_ref)?;
        let h_scm = s.clone_dtoh(&sc_mma)?;
        let mut sc_num = 0f64;
        let mut sc_den = 0f64;
        for (a_v, b_v) in h_scm.iter().zip(h_scr.iter()) {
            let d = f64::from(*a_v - *b_v);
            sc_num += d * d;
            sc_den += f64::from(*b_v) * f64::from(*b_v);
        }
        let sc_rel = (sc_num / sc_den.max(1e-12)).sqrt();
        assert!(sc_rel < 1e-3, "score_qsa_groups_mma rel_l2={sc_rel}");

        let kv_len_g = 3100usize;
        let n_g = 11usize;
        let past_g = kv_len_g - n_g;
        let picks_g: Vec<i32> = (0..n_g)
            .flat_map(|t| (0..2051).map(move |k| ((t * 3 + k) % (past_g + 1)) as i32))
            .collect();
        let q_g_host: Vec<u16> = (0..n_g * 4096)
            .map(|i| bf(((i * 3 % 19) as f32 - 9.0) * 0.05))
            .collect();
        let kv_g_host: Vec<u16> = (0..kv_len_g * 512)
            .map(|i| bf(((i * 11 % 23) as f32 - 11.0) * 0.08))
            .collect();
        let v_g_host: Vec<u16> = (0..kv_len_g * 512)
            .map(|i| bf(((i * 13 % 29) as f32 - 10.0) * 0.08))
            .collect();
        let qg_g_host: Vec<u16> = (0..n_g * 8192)
            .map(|i| bf(((i * 5 % 17) as f32 - 8.0) * 0.1))
            .collect();
        let d_qg = s.clone_htod(&q_g_host)?;
        let d_kg = s.clone_htod(&kv_g_host)?;
        let d_vg = s.clone_htod(&v_g_host)?;
        let d_qgg = s.clone_htod(&qg_g_host)?;
        let d_pk = s.clone_htod(&picks_g)?;
        let mut o_gqa_ref = s.alloc_zeros::<u16>(n_g * 4096)?;
        let mut o_gqa_mma = s.alloc_zeros::<u16>(n_g * 4096)?;
        let gqa_ref_fn = gpu.module.load_function("sparse_attention_gqa")?;
        let gqa_mma_fn = gpu.module.load_function("sparse_attention_gqa_mma")?;
        assert_eq!(
            gqa_mma_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "sparse_attention_gqa_mma spilled to local memory"
        );
        let past_gi = past_g as i32;
        let budget_i = 2048i32;
        launch!(
            gpu.stream,
            &gqa_ref_fn,
            n_g,
            2,
            256,
            &d_qg,
            &d_kg,
            &d_vg,
            &d_qgg,
            &d_pk,
            &mut o_gqa_ref,
            &past_gi,
            &budget_i
        );
        launch!(
            gpu.stream,
            &gqa_mma_fn,
            n_g,
            2,
            128,
            &d_qg,
            &d_kg,
            &d_vg,
            &d_qgg,
            &d_pk,
            &mut o_gqa_mma,
            &past_gi,
            &budget_i
        );
        let d_gqa_mma =
            crate::replay::diff_bf16(&s.clone_dtoh(&o_gqa_mma)?, &s.clone_dtoh(&o_gqa_ref)?)?;
        assert!(
            d_gqa_mma.rel_l2 < 1e-3,
            "sparse_attention_gqa_mma diff={d_gqa_mma:?}"
        );

        // Bit-exactness of qsa_prep_fused (n=1, 5, 19) & qsa_index_fused (rem=0..3).
        let text = TextOps::new(gpu.stream.clone())?;
        let split_fn = gpu.module.load_function("split_queries")?;
        let rope_fn = gpu.module.load_function("qsa_rope")?;
        let prep_fused_fn = gpu.module.load_function("qsa_prep_fused")?;
        let prep_prefill_fn = gpu.module.load_function("qsa_prep_prefill")?;
        assert_eq!(
            prep_prefill_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "qsa_prep_prefill spilled to local memory"
        );
        let pack_fn = gpu.module.load_function("pack_index")?;
        let group_fn = gpu.module.load_function("group_index")?;
        let idx_rope_fn = gpu.module.load_function("index_rope")?;
        let idx_fused_fn = gpu.module.load_function("qsa_index_fused")?;
        let qn = s.clone_htod(
            &(0..256)
                .map(|i| bf((i as f32 - 128.0) * 0.003))
                .collect::<Vec<_>>(),
        )?;
        let kn = s.clone_htod(
            &(0..256)
                .map(|i| bf((i as f32 - 64.0) * 0.004))
                .collect::<Vec<_>>(),
        )?;
        let iqn = s.clone_htod(
            &(0..128)
                .map(|i| bf((i as f32 - 32.0) * 0.005))
                .collect::<Vec<_>>(),
        )?;
        let ikn = s.clone_htod(
            &(0..128)
                .map(|i| bf((i as f32 - 16.0) * 0.006))
                .collect::<Vec<_>>(),
        )?;
        for n_t in [1usize, 5usize, 19usize] {
            let past_t = 9i32;
            let (cos_h, sin_h) = rotary(past_t as usize, n_t, 10000.0);
            let d_cos = s.clone_htod(&cos_h)?;
            let d_sin = s.clone_htod(&sin_h)?;
            let d_qgp = s.clone_htod(
                &(0..n_t * 8192)
                    .map(|i| bf(((i * 3 % 29) as f32 - 14.0) * 0.07))
                    .collect::<Vec<_>>(),
            )?;
            let d_kp = s.clone_htod(
                &(0..n_t * 512)
                    .map(|i| bf(((i * 5 % 23) as f32 - 11.0) * 0.08))
                    .collect::<Vec<_>>(),
            )?;
            let d_vp = s.clone_htod(
                &(0..n_t * 512)
                    .map(|i| bf(((i * 7 % 19) as f32 - 9.0) * 0.09))
                    .collect::<Vec<_>>(),
            )?;
            let d_ixp = s.clone_htod(
                &(0..n_t * 640)
                    .map(|i| bf(((i * 11 % 31) as f32 - 15.0) * 0.06))
                    .collect::<Vec<_>>(),
            )?;
            let mut q_sep = s.alloc_zeros::<u16>(n_t * 4096)?;
            let mut iq_sep = s.alloc_zeros::<u16>(n_t * 512)?;
            launch!(
                gpu.stream,
                &split_fn,
                n_t,
                1,
                256,
                &d_qgp,
                &mut q_sep,
                &d_ixp,
                &mut iq_sep
            );
            let q_nr = text.rms_norm(&q_sep, &qn, 256, 1e-6, None)?;
            let k_nr = text.rms_norm(&d_kp, &kn, 256, 1e-6, None)?;
            let iq_nr = text.rms_norm(&iq_sep, &iqn, 128, 1e-6, None)?;
            let mut rq_ref = s.alloc_zeros::<u16>(n_t * 4096)?;
            let mut riq_ref = s.alloc_zeros::<u16>(n_t * 512)?;
            let mut keys_ref = s.alloc_zeros::<u16>((past_t as usize + n_t) * 512)?;
            let mut vals_ref = s.alloc_zeros::<u16>((past_t as usize + n_t) * 512)?;
            launch!(
                gpu.stream,
                &rope_fn,
                n_t,
                1,
                256,
                &q_nr,
                &k_nr,
                &d_vp,
                &iq_nr,
                &d_cos,
                &d_sin,
                &mut rq_ref,
                &mut keys_ref,
                &mut vals_ref,
                &mut riq_ref,
                &past_t
            );
            let mut rq_f = s.alloc_zeros::<u16>(n_t * 4096)?;
            let mut riq_f = s.alloc_zeros::<u16>(n_t * 512)?;
            let mut keys_f = s.alloc_zeros::<u16>((past_t as usize + n_t) * 512)?;
            let mut vals_f = s.alloc_zeros::<u16>((past_t as usize + n_t) * 512)?;
            let n_ti = n_t as i32;
            let eps_v = 1e-6f32;
            launch!(
                gpu.stream,
                &prep_fused_fn,
                n_t,
                22,
                64,
                &d_qgp,
                &d_kp,
                &d_vp,
                &d_ixp,
                &qn,
                &kn,
                &iqn,
                &d_cos,
                &d_sin,
                &mut rq_f,
                &mut keys_f,
                &mut vals_f,
                &mut riq_f,
                &past_t,
                &n_ti,
                &eps_v
            );
            assert_eq!(s.clone_dtoh(&rq_f)?, s.clone_dtoh(&rq_ref)?, "rq n={n_t}");
            assert_eq!(
                s.clone_dtoh(&riq_f)?,
                s.clone_dtoh(&riq_ref)?,
                "riq n={n_t}"
            );
            assert_eq!(
                s.clone_dtoh(&keys_f)?,
                s.clone_dtoh(&keys_ref)?,
                "keys n={n_t}"
            );
            assert_eq!(
                s.clone_dtoh(&vals_f)?,
                s.clone_dtoh(&vals_ref)?,
                "vals n={n_t}"
            );
            if n_t >= 8 {
                let mut rq_p = s.alloc_zeros::<u16>(n_t * 4096)?;
                let mut riq_p = s.alloc_zeros::<u16>(n_t * 512)?;
                let mut keys_p = s.alloc_zeros::<u16>((past_t as usize + n_t) * 512)?;
                let mut vals_p = s.alloc_zeros::<u16>((past_t as usize + n_t) * 512)?;
                launch!(
                    gpu.stream,
                    &prep_prefill_fn,
                    n_t,
                    3,
                    256,
                    &d_qgp,
                    &d_kp,
                    &d_vp,
                    &d_ixp,
                    &qn,
                    &kn,
                    &iqn,
                    &d_cos,
                    &d_sin,
                    &mut rq_p,
                    &mut keys_p,
                    &mut vals_p,
                    &mut riq_p,
                    &past_t,
                    &n_ti,
                    &eps_v
                );
                assert_eq!(
                    s.clone_dtoh(&rq_p)?,
                    s.clone_dtoh(&rq_ref)?,
                    "prefill rq n={n_t}"
                );
                assert_eq!(
                    s.clone_dtoh(&riq_p)?,
                    s.clone_dtoh(&riq_ref)?,
                    "prefill riq n={n_t}"
                );
                assert_eq!(
                    s.clone_dtoh(&keys_p)?,
                    s.clone_dtoh(&keys_ref)?,
                    "prefill keys n={n_t}"
                );
                assert_eq!(
                    s.clone_dtoh(&vals_p)?,
                    s.clone_dtoh(&vals_ref)?,
                    "prefill vals n={n_t}"
                );
            }
        }
        for rem in 0..4i32 {
            let past_i = 8 + rem;
            let (cos_h, sin_h) = rotary(past_i as usize, 1, 10000.0);
            let d_cos = s.clone_htod(&cos_h)?;
            let d_sin = s.clone_htod(&sin_h)?;
            let d_ix = s.clone_htod(
                &(0..640)
                    .map(|i| bf(((i * 13 % 29) as f32 - 14.0) * 0.08))
                    .collect::<Vec<_>>(),
            )?;
            let tail_init: Vec<u16> = (0..1024)
                .map(|i| bf(((i * 7 % 21) as f32 - 10.0) * 0.05))
                .collect();
            let mut tail_ref = s.clone_htod(&tail_init)?;
            let mut tail_f = s.clone_htod(&tail_init)?;
            let mut comp_ref = s.alloc_zeros::<u16>(8 * 128)?;
            let mut comp_f = s.alloc_zeros::<u16>(8 * 128)?;
            let count_i = rem + 1;
            let start_i = past_i / 4;
            let mut packed = s.alloc_zeros::<u16>(1024)?;
            let mut means = s.alloc_zeros::<u16>(128)?;
            launch!(
                gpu.stream,
                &pack_fn,
                count_i as usize,
                1,
                256,
                &d_ix,
                &d_cos,
                &d_sin,
                &tail_ref,
                &mut packed,
                &rem
            );
            launch!(
                gpu.stream,
                &group_fn,
                1,
                1,
                128,
                &packed,
                &mut means,
                &mut tail_ref,
                &count_i
            );
            let normed_m = text.rms_norm(&means, &ikn, 128, 1e-6, None)?;
            launch!(
                gpu.stream,
                &idx_rope_fn,
                1,
                1,
                128,
                &normed_m,
                &packed,
                &mut comp_ref,
                &start_i
            );
            let eps_v = 1e-6f32;
            launch!(
                gpu.stream,
                &idx_fused_fn,
                1,
                1,
                128,
                &d_ix,
                &d_cos,
                &d_sin,
                &ikn,
                &mut tail_f,
                &mut comp_f,
                &past_i,
                &eps_v
            );
            assert_eq!(
                s.clone_dtoh(&tail_f)?,
                s.clone_dtoh(&tail_ref)?,
                "tail rem={rem}"
            );
            assert_eq!(
                s.clone_dtoh(&comp_f)?,
                s.clone_dtoh(&comp_ref)?,
                "comp rem={rem}"
            );
        }

        // Bit-exactness of delta_conv_parallel + delta_conv_save_history vs sequential delta_conv (n = 2, 3, 65, 256).
        let conv_seq_fn = gpu.module.load_function("delta_conv")?;
        let conv_par_fn = gpu.module.load_function("delta_conv_parallel")?;
        let conv_hist_fn = gpu.module.load_function("delta_conv_save_history")?;
        assert_eq!(
            conv_par_fn.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "delta_conv_parallel spilled to local memory"
        );
        let conv_w = s.clone_htod(
            &(0..CONV)
                .map(|i| bf(((i * 7 % 23) as f32 - 11.0) * 0.04))
                .collect::<Vec<_>>(),
        )?;
        let conv_h_init: Vec<u16> = (0..CONV)
            .map(|i| bf(((i * 3 % 19) as f32 - 9.0) * 0.05))
            .collect();
        for n_c in [2usize, 3usize, 65usize, 256usize] {
            let n_ci = n_c as i32;
            let conv_x = s.clone_htod(
                &(0..n_c * 8192)
                    .map(|i| bf(((i * 5 % 29) as f32 - 14.0) * 0.06))
                    .collect::<Vec<_>>(),
            )?;
            let mut h_seq = s.clone_htod(&conv_h_init)?;
            let mut h_par = s.clone_htod(&conv_h_init)?;
            let mut y_seq = s.alloc_zeros::<u16>(n_c * 8192)?;
            let mut y_par = s.alloc_zeros::<u16>(n_c * 8192)?;
            launch!(
                gpu.stream,
                &conv_seq_fn,
                32,
                1,
                256,
                &conv_x,
                &conv_w,
                &mut h_seq,
                &mut y_seq,
                &n_ci
            );
            launch!(
                gpu.stream,
                &conv_par_fn,
                8,
                n_c.div_ceil(32),
                256,
                &conv_x,
                &conv_w,
                &h_par,
                &mut y_par,
                &n_ci
            );
            launch!(
                gpu.stream,
                &conv_hist_fn,
                32,
                1,
                256,
                &conv_x,
                &mut h_par,
                &n_ci
            );
            assert_eq!(
                s.clone_dtoh(&y_par)?,
                s.clone_dtoh(&y_seq)?,
                "delta_conv_parallel y mismatch n={n_c}"
            );
            assert_eq!(
                s.clone_dtoh(&h_par)?,
                s.clone_dtoh(&h_seq)?,
                "delta_conv_save_history mismatch n={n_c}"
            );
        }

        // Bit-exactness of qsa_index_chunk_fused vs separate kernels at n=256 (aligned past=8).
        let idx_chunk_fn = gpu.module.load_function("qsa_index_chunk_fused")?;
        let n_ck = 256usize;
        let past_ck = 8i32;
        let rem_ck = 0i32;
        let count_ck = n_ck as i32;
        let start_ck = past_ck / 4;
        let groups_ck = n_ck / 4;
        let (cos_ck_h, sin_ck_h) = rotary(past_ck as usize, n_ck, 10000.0);
        let d_cos_ck = s.clone_htod(&cos_ck_h)?;
        let d_sin_ck = s.clone_htod(&sin_ck_h)?;
        let d_ix_ck = s.clone_htod(
            &(0..n_ck * 640)
                .map(|i| bf(((i * 11 % 29) as f32 - 14.0) * 0.07))
                .collect::<Vec<_>>(),
        )?;
        let tail_ck_init: Vec<u16> = (0..1024)
            .map(|i| bf(((i * 3 % 17) as f32 - 8.0) * 0.05))
            .collect();
        let mut tail_ck_ref = s.clone_htod(&tail_ck_init)?;
        let mut tail_ck_f = s.clone_htod(&tail_ck_init)?;
        let mut comp_ck_ref = s.alloc_zeros::<u16>(70 * 128)?;
        let mut comp_ck_f = s.alloc_zeros::<u16>(70 * 128)?;
        let mut packed_ck = s.alloc_zeros::<u16>(groups_ck * 1024)?;
        let mut means_ck = s.alloc_zeros::<u16>(groups_ck * 128)?;
        launch!(
            gpu.stream,
            &pack_fn,
            n_ck,
            1,
            256,
            &d_ix_ck,
            &d_cos_ck,
            &d_sin_ck,
            &tail_ck_ref,
            &mut packed_ck,
            &rem_ck
        );
        launch!(
            gpu.stream,
            &group_fn,
            groups_ck,
            1,
            128,
            &packed_ck,
            &mut means_ck,
            &mut tail_ck_ref,
            &count_ck
        );
        let normed_ck = text.rms_norm(&means_ck, &ikn, 128, 1e-6, None)?;
        launch!(
            gpu.stream,
            &idx_rope_fn,
            groups_ck,
            1,
            128,
            &normed_ck,
            &packed_ck,
            &mut comp_ck_ref,
            &start_ck
        );
        let eps_ck = 1e-6f32;
        launch!(
            gpu.stream,
            &idx_chunk_fn,
            groups_ck,
            1,
            128,
            &d_ix_ck,
            &d_cos_ck,
            &d_sin_ck,
            &ikn,
            &mut tail_ck_f,
            &mut comp_ck_f,
            &start_ck,
            &eps_ck
        );
        assert_eq!(
            s.clone_dtoh(&tail_ck_f)?,
            s.clone_dtoh(&tail_ck_ref)?,
            "qsa_index_chunk_fused tail"
        );
        assert_eq!(
            s.clone_dtoh(&comp_ck_f)?,
            s.clone_dtoh(&comp_ck_ref)?,
            "qsa_index_chunk_fused compressed"
        );
        // Controlled select_groups_from_scores test covering 2-scan compaction (s_bincnt <= 1024)
        // and fallback (> 1024), including lowest-g tie-breaking in reverse order.
        for large_bin in [false, true] {
            let past_c = 16_384i32;
            let n_c = 3usize;
            let mg_c = (past_c as usize + n_c) / 4;
            let mut scores_h = vec![0.0f32; n_c * mg_c];
            for q_idx in 0..n_c {
                let row_s = &mut scores_h[q_idx * mg_c..(q_idx + 1) * mg_c];
                for (g, cell) in row_s.iter_mut().enumerate().take(mg_c) {
                    // Put lower values on lower g and slightly higher values on higher g so
                    // unordered atomic compaction must sort ties ascending by g.
                    *cell = if large_bin && g < 1500 {
                        15.0
                    } else if (2000..2480).contains(&g) {
                        20.0 + (g as f32) * 1e-4
                    } else if (50..120).contains(&g) {
                        15.0 // 70 boundary ties cleanly inside the boundary bin
                    } else {
                        1.0 + ((mg_c - g) as f32) * 1e-6
                    };
                }
            }
            let d_scores = s.clone_htod(&scores_h)?;
            let mut d_picks = s.alloc_zeros::<i32>(n_c * (budget as usize + 3))?;
            let mg_ci = mg_c as i32;
            launch!(
                gpu.stream,
                &from_scores_fn,
                n_c,
                1,
                256,
                &d_scores,
                &mut d_picks,
                &past_c,
                &budget,
                &mg_ci
            );
            let got = s.clone_dtoh(&d_picks)?;
            let stride = budget as usize + 3;
            for q_idx in 0..n_c {
                let valid = past_c as usize + q_idx + 1;
                let groups = valid / 4;
                let keep = groups.min(budget as usize / 4);
                let row_s = &scores_h[q_idx * mg_c..(q_idx + 1) * mg_c];
                let mut pairs: Vec<(u32, usize)> = (0..groups)
                    .map(|g| {
                        let v = row_s[g];
                        (if v <= 0.0 { 0u32 } else { v.to_bits() }, g)
                    })
                    .collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut want_ids: Vec<i32> = pairs[..keep]
                    .iter()
                    .flat_map(|&(_, g)| (0..4).map(move |off| (g * 4 + off) as i32))
                    .collect();
                want_ids.sort_unstable();
                let got_row = &got[q_idx * stride..q_idx * stride + keep * 4];
                assert_eq!(
                    got_row,
                    want_ids.as_slice(),
                    "controlled select_groups_from_scores mismatch large_bin={large_bin} q={q_idx}"
                );
            }
        }
        Ok(())
    }

    /// One step over several sessions, some with consecutive positions, against a step per
    /// position. The rows need every attention kernel at once and cross every threshold.
    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_rows_of_a_step_match_single_rows() -> Result<()> {
        use crate::{
            exec::AuxBranch,
            step::testing::{noise, upload},
        };
        use sha2::{Digest, Sha256};

        let ctx = CudaContext::new(0)?;
        // SAFETY: the two streams are synchronized by explicit events.
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let mut ops = AttentionOps::new(s.clone(), &testing::config()?)?;
        let mut aux = AuxBranch::new(&ctx)?;
        let (qsa, delta) = (testing::qsa(&s, 0)?, testing::delta(&s, 0)?);
        let digest = |q: &QsaCache, d: &DeltaCache| -> Result<_> {
            let mut sum = Sha256::new();
            q.digest(&s, &mut sum)?;
            d.digest(&s, &mut sum)?;
            Ok(sum.finalize())
        };
        // The layer that a state belongs to is only a place in the step.
        const DELTA: usize = 0;
        const QSA: usize = 3;
        let write = |d: &mut StepInput, g: usize, q: &QsaCache, l: &DeltaCache, n: usize, at| {
            d.group(g, at, n);
            d.state(DELTA, g, &l.pointers(&s));
            d.state(QSA, g, &q.pointers(&s));
            for i in 0..n {
                let (cos, sin) = rotary(q.past + i, 1, 1e7);
                d.past[at + i] = (q.past + i) as i32;
                d.cos[at + i].copy_from_slice(&cos);
                d.sin[at + i].copy_from_slice(&sin);
            }
        };
        // Tokens read, then rows in the step.
        let few = [(3usize, 1usize), (40, 4), (255, 1)];
        let budget = [(254, 3), (700, 1), (2045, 3), (1023, 4)];
        let all = [(3, 1), (254, 4), (2046, 4), (4096, 4), (900, 1), (4999, 2)];
        for (case, sessions) in [&few[..], &budget, &all].into_iter().enumerate() {
            let rows: usize = sessions.iter().map(|s| s.1).sum();
            let x = noise(&s, rows * H, 50 + case as u64)?;
            let mut fresh = |past: usize, seed: u64| -> Result<(QsaCache, DeltaCache)> {
                let (mut q, mut l) = (ops.qsa_cache(5004)?, ops.delta_cache()?);
                let x = noise(&s, past * H, seed)?;
                ops.qsa(&x, &qsa, &mut q)?;
                ops.delta(&x, &delta, &mut l)?;
                Ok((q, l))
            };
            let mut caches = Vec::new();
            let mut alone = Vec::new();
            for (g, &(past, _)) in sessions.iter().enumerate() {
                caches.push(fresh(past, 60 + g as u64)?);
                alone.push(fresh(past, 60 + g as u64)?);
            }
            let mut want = Vec::new();
            let mut row = 0;
            for ((q, l), &(_, n)) in alone.iter_mut().zip(sessions) {
                let (mut plain_q, mut plain_l) = (ops.qsa_cache(5004)?, ops.delta_cache()?);
                for (to, from) in [
                    (&mut plain_q.keys, &q.keys),
                    (&mut plain_q.values, &q.values),
                    (&mut plain_q.compressed, &q.compressed),
                    (&mut plain_q.tail, &q.tail),
                    (&mut plain_l.conv, &l.conv),
                ] {
                    s.memcpy_dtod(&**from, to.write())?;
                }
                s.memcpy_dtod(&*l.state, plain_l.state.write())?;
                plain_q.past = q.past;
                for _ in 0..n {
                    let mut x1 = s.alloc_zeros::<u16>(H)?;
                    s.memcpy_dtod(&x.slice(row * H..(row + 1) * H), &mut x1)?;
                    let input = upload(&s, |d| write(d, 0, q, l, 1, 0))?;
                    let step = Step::new(&input, 1, ops.regime([q.past]));
                    let y = s.clone_dtoh(&*ops.qsa_rows(&x1, &qsa, &step, QSA, &mut aux)?)?;
                    let z = s.clone_dtoh(&*ops.delta_rows(&x1, &delta, &step, DELTA, &mut aux)?)?;
                    q.past += 1;
                    // The path that the references were checked with.
                    let (plain, _) = ops.qsa(&x1, &qsa, &mut plain_q)?;
                    let off = crate::replay::diff_bf16(&y, &s.clone_dtoh(&*plain)?)?;
                    assert!(off.rel_l2 < 0.01, "{case} {row} {off:?}");
                    let plain = ops.delta_with_aux(&x1, &delta, &mut plain_l, Some(&mut aux))?;
                    assert!(z == s.clone_dtoh(&*plain)?, "DeltaNet {case} {row}");
                    want.push((y, z));
                    row += 1;
                }
            }
            let input = upload(&s, |d| {
                let mut first = 0;
                for (g, ((q, l), &(_, n))) in caches.iter().zip(sessions).enumerate() {
                    write(d, g, q, l, n, first);
                    first += n;
                }
            })?;
            let past = sessions.iter().flat_map(|&(past, n)| past..past + n);
            let regime = ops.regime(past);
            assert_eq!(regime.split, case > 0);
            assert_eq!(
                regime.scalar && (regime.mma || !ops.has_bf16_mma),
                case == 2
            );
            let step = Step::new(&input, rows, regime);
            let y = s.clone_dtoh(&*ops.qsa_rows(&x, &qsa, &step, QSA, &mut aux)?)?;
            let z = s.clone_dtoh(&*ops.delta_rows(&x, &delta, &step, DELTA, &mut aux)?)?;
            for (row, (want_y, want_z)) in want.iter().enumerate() {
                assert!(want_y.iter().all(|v| v & 0x7f80 != 0x7f80), "not finite");
                assert!(want_y.iter().any(|v| v & 0x7fff != 0), "all zero");
                assert!(y[row * H..][..H] == *want_y, "attention {case} row {row}");
                assert!(z[row * H..][..H] == *want_z, "DeltaNet {case} row {row}");
            }
            for (g, ((q, l), (want_q, want_l))) in caches.iter_mut().zip(&alone).enumerate() {
                q.past += sessions[g].1;
                assert_eq!(digest(q, l)?, digest(want_q, want_l)?, "state {case} {g}");
            }
        }
        ctx.check_err()?;
        Ok(())
    }

    /// The same DeltaNet step from the same states, again and again. A race between the warps of a
    /// block changed a state in a few steps of a hundred, so a single comparison misses it.
    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_delta_steps_repeat_bit_exact() -> Result<()> {
        use crate::{
            exec::AuxBranch,
            step::testing::{noise, upload},
        };

        const ROUNDS: usize = 500;
        let ctx = CudaContext::new(0)?;
        // SAFETY: the two streams are synchronized by explicit events.
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
        );
        let config = rllm_checkpoint::qwen4::Config::parse(&std::fs::read(path)?)?;
        let mut t = config.text_config;
        t.indexer_budget = Some(2048);
        t.output_gate_type = Some("sigmoid".into());
        t.hidden_act = Some("silu".into());
        t.rms_norm_eps = Some(1e-6);
        t.rope_parameters.rope_theta = Some(1e7);
        let mut ops = AttentionOps::new(s.clone(), &t)?;
        let mut aux = AuxBranch::new(&ctx)?;
        let w = |len: usize, seed: u64| noise(&s, len, seed).map(Weight::from);
        let delta = DeltaWeights {
            qkv: w(8192 * H, 11)?,
            z: w(4096 * H, 12)?,
            a: w(32 * H, 13)?,
            b: w(32 * H, 14)?,
            conv: w(CONV, 15)?,
            log_a: w(32, 16)?,
            bias: w(32, 17)?,
            norm: w(128, 18)?,
            out: w(4096 * H, 19)?,
        };
        // Rows of each session: 16 in all, the most that a step takes.
        let sessions = [1usize, 4, 4, 4, 1, 2];
        let rows: usize = sessions.iter().sum();
        let mut start = Vec::new();
        for g in 0..sessions.len() {
            let mut cache = ops.delta_cache()?;
            ops.delta(&noise(&s, 64 * H, 60 + g as u64)?, &delta, &mut cache)?;
            start.push(cache);
        }
        let copy = |ops: &AttentionOps, from: &DeltaCache| -> Result<DeltaCache> {
            let mut to = ops.delta_cache()?;
            s.memcpy_dtod(&*from.conv, to.conv.write())?;
            s.memcpy_dtod(&*from.state, to.state.write())?;
            Ok(to)
        };
        let x = noise(&s, rows * H, 52)?;
        let x1 = noise(&s, H, 53)?;
        let mut first = None;
        for round in 0..ROUNDS {
            let caches = start
                .iter()
                .map(|from| copy(&ops, from))
                .collect::<Result<Vec<_>>>()?;
            let input = upload(&s, |d| {
                let mut at = 0;
                for (g, (cache, &n)) in caches.iter().zip(&sessions).enumerate() {
                    d.group(g, at, n);
                    d.state(0, g, &cache.pointers(&s));
                    at += n;
                }
            })?;
            let step = Step::new(&input, rows, ops.regime([1]));
            let y = s.clone_dtoh(&*ops.delta_rows(&x, &delta, &step, 0, &mut aux)?)?;
            let mut one = copy(&ops, &start[0])?;
            let y1 = ops.delta_with_aux(&x1, &delta, &mut one, Some(&mut aux))?;
            let y1 = s.clone_dtoh(&*y1)?;
            let states = caches
                .iter()
                .chain([&one])
                .map(|cache| {
                    let state = s.clone_dtoh(&*cache.state)?;
                    Ok(state.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                })
                .collect::<Result<Vec<_>>>()?;
            let now = (y, y1, states);
            let want = first.get_or_insert_with(|| now.clone());
            assert!(now.0 == want.0, "rows differ in round {round}");
            assert!(now.1 == want.1, "the single row differs in round {round}");
            for (g, (now, want)) in now.2.iter().zip(&want.2).enumerate() {
                assert!(now == want, "state {g} differs in round {round}");
            }
        }
        ctx.check_err()?;
        Ok(())
    }
}
