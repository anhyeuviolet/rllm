//! Numerical diff metrics, `tolerance.json` checker, and checkpoint/reference replay.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use cudarc::driver::CudaContext;
use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne};
use rllm_checkpoint::manifest::{Identity, Manifest};
use rllm_checkpoint::safetensors::{Dtype, SavedTensors};
use serde::{Deserialize, Serialize};

use crate::gemm::{
    Bf16Gemm, Fp8BlockGemm, cpu_bf16_gemm_nt, cpu_fp8_block128_emulated_nt,
    cpu_fp8_block128_noact_nt,
};
use crate::{Result, RuntimeError, weights::Weights};

/// Numerical comparison matching `tools/target/ref/tolerance.py` (`rel_l2` and `peak = max_abs / max_ref`).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct DiffMetrics {
    pub max_abs: f64,
    pub max_ref: f64,
    pub rel_l2: f64,
    pub peak: f64,
}

pub fn diff_bf16(actual: &[u16], expected: &[u16]) -> Result<DiffMetrics> {
    diff_values(actual, expected, bf16_to_f32)
}

pub fn diff_f32(actual: &[f32], expected: &[f32]) -> Result<DiffMetrics> {
    diff_values(actual, expected, |x| x)
}

fn diff_values<T: Copy>(
    actual: &[T],
    expected: &[T],
    decode: impl Fn(T) -> f32,
) -> Result<DiffMetrics> {
    if actual.len() != expected.len() {
        return Err(RuntimeError::Verification(format!(
            "length mismatch: actual {} vs expected {}",
            actual.len(),
            expected.len()
        )));
    }
    let mut sum_sq_diff = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut max_ref = 0.0f64;
    for (idx, (&a_value, &b_value)) in actual.iter().zip(expected).enumerate() {
        let a = decode(a_value) as f64;
        let b = decode(b_value) as f64;
        if !a.is_finite() || !b.is_finite() {
            return Err(RuntimeError::Verification(format!(
                "non-finite value at index {idx} (actual={a}, expected={b})"
            )));
        }
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        max_ref = max_ref.max(b.abs());
        sum_sq_diff += d * d;
        sum_sq_ref += b * b;
    }
    let rel_l2 = sum_sq_diff.sqrt() / sum_sq_ref.sqrt().max(1e-30);
    let peak = max_abs / max_ref.max(1e-30);
    Ok(DiffMetrics {
        max_abs,
        max_ref,
        rel_l2,
        peak,
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct BlockLimit {
    pub rel_l2: f64,
    pub max_abs_over_max_ref: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToleranceBlock {
    pub limit: Option<BlockLimit>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToleranceFile {
    #[serde(default)]
    pub router_logit_limit: Option<f64>,
    pub blocks: HashMap<String, ToleranceBlock>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunPrompt {
    pub name: String,
    pub ids: Vec<i64>,
    /// Its images, for a reference of `image_prompts.py`.
    #[serde(default)]
    pub images: Vec<crate::replay_images::ImageEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunInner {
    pub layers: usize,
    pub prompts: Vec<RunPrompt>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunReport {
    pub run: RunInner,
}

pub(crate) fn read_tensor_bytes(
    checkpoint_dir: &Path,
    manifest: &Manifest,
    name: &str,
) -> Result<(Dtype, Vec<u64>, Vec<u8>)> {
    let entry = manifest
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| RuntimeError::Invalid(format!("tensor {name} missing from manifest")))?;
    let path = checkpoint_dir.join(&entry.file);
    let mut file = File::open(&path)?;
    let mut buf = vec![0u8; entry.bytes as usize];
    file.seek(SeekFrom::Start(entry.file_offset))?;
    file.read_exact(&mut buf)?;
    Ok((entry.dtype, entry.shape.clone(), buf))
}

pub(crate) fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

pub(crate) fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Runs single-expert FP8 + shared-expert BF16 smoke checks on real Layer 0 Expert 0 from `<checkpoint_dir>`.
pub fn smoke_real_checkpoint_layer0(
    checkpoint_dir: &Path,
    gpu_ordinal: usize,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    let (config, manifest) = Manifest::read(checkpoint_dir, Identity::default())?;
    let ctx = CudaContext::new(gpu_ordinal)?;
    let stream = ctx.new_stream()?;
    let mut bf16_gemm = Bf16Gemm::new(stream.clone())?;
    let fp8_gemm = Fp8BlockGemm::new(&ctx, stream.clone())?;

    let hidden = config.text_config.hidden_size as usize;
    let inter = config.text_config.moe_intermediate_size as usize;
    let shared_inter = config.text_config.shared_expert_intermediate_size as usize;

    // 1. Deterministic test activations (17 rows), including varied magnitudes so `noact` diverges.
    let n_rows = 17usize;
    let mk_act = |cols: usize, seed: usize| -> Vec<u16> {
        (0..n_rows * cols)
            .map(|i| {
                let row = i / cols;
                let col = i % cols;
                let base = (((i * 37 + seed) % 41) as f32 - 20.0) * 0.05;
                let v = if col == 0 && row.is_multiple_of(3) {
                    base * 40.0
                } else {
                    base
                };
                f32_to_bf16_rne(v)
            })
            .collect()
    };

    let pool = Weights::window(checkpoint_dir, &manifest, &stream, 0..1)?;
    let workspace = crate::workspace::Workspace::new(&pool)?;
    let _guard = workspace.enter();
    let base = "model.language_model.layers.0.mlp.experts.0.";
    for (proj, n_dim, k_dim) in [
        ("gate_proj", inter, hidden),
        ("up_proj", inter, hidden),
        ("down_proj", hidden, inter),
    ] {
        let (_, _, w_raw) =
            read_tensor_bytes(checkpoint_dir, &manifest, &format!("{base}{proj}.weight"))?;
        let (_, _, s_raw) = read_tensor_bytes(
            checkpoint_dir,
            &manifest,
            &format!("{base}{proj}.weight_scale_inv"),
        )?;
        let s_f32 = bytes_to_f32(&s_raw);
        let x_host = mk_act(k_dim, n_dim);
        let x_dev = stream.clone_htod(&x_host)?;
        let w_dev = pool.fp8(&format!("{base}{proj}.weight"))?;
        let s_dev = pool.f32(&format!("{base}{proj}.weight_scale_inv"))?;

        let mut y_dev = stream.alloc_zeros::<u16>(n_rows * n_dim)?;
        fp8_gemm.matmul_bf16(&x_dev, &w_dev, &s_dev, &mut y_dev, n_rows, n_dim, k_dim)?;
        let mut y_noact_dev = stream.alloc_zeros::<u16>(n_rows * n_dim)?;
        fp8_gemm.matmul_noact_bf16(
            &x_dev,
            &w_dev,
            &s_dev,
            &mut y_noact_dev,
            n_rows,
            n_dim,
            k_dim,
        )?;
        let y_gpu = stream.clone_dtoh(&y_dev)?;
        let y_noact_gpu = stream.clone_dtoh(&y_noact_dev)?;
        stream.synchronize()?;

        let y_emu = cpu_fp8_block128_emulated_nt(&x_host, &w_raw, &s_f32, n_rows, n_dim, k_dim);
        let y_noact_cpu = cpu_fp8_block128_noact_nt(&x_host, &w_raw, &s_f32, n_rows, n_dim, k_dim);
        let d_emu = diff_bf16(&y_gpu, &y_emu)?;
        let d_noact = diff_bf16(&y_gpu, &y_noact_gpu)?;
        let d_noact_cpu = diff_bf16(&y_noact_gpu, &y_noact_cpu)?;
        println!(
            "{}",
            serde_json::json!({
                "proj": proj,
                "shape": [n_dim, k_dim],
                "gpu_vs_emulated": d_emu,
                "gpu_vs_noact": d_noact,
                "noact_gpu_vs_cpu": d_noact_cpu,
            })
        );
        summary.diff(&format!("{proj}.fp8"), &d_emu);
        summary.diff(&format!("{proj}.noact"), &d_noact_cpu);
        if d_emu.rel_l2 >= 0.0024 {
            return Err(RuntimeError::Verification(format!(
                "{proj}: FP8 rel_l2 {} >= 0.0024",
                d_emu.rel_l2
            )));
        }
        if d_noact_cpu.rel_l2 >= 0.0024 {
            return Err(RuntimeError::Verification(format!(
                "{proj}: noact GPU/CPU mismatch {}",
                d_noact_cpu.rel_l2
            )));
        }
    }

    // 2. Shared expert BF16 cuBLASLt smoke on Layer 0 `shared_expert.gate_proj`.
    let (_, _, sw_raw) = read_tensor_bytes(
        checkpoint_dir,
        &manifest,
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    )?;
    let sw_u16 = bytes_to_u16(&sw_raw);
    let sx_host = mk_act(hidden, 99);
    let sx_dev = stream.clone_htod(&sx_host)?;
    let sw_dev = pool.bf16("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight")?;
    let mut sy_dev = stream.alloc_zeros::<u16>(n_rows * shared_inter)?;
    bf16_gemm.matmul_nt(&sx_dev, &sw_dev, &mut sy_dev, n_rows, shared_inter, hidden)?;
    let sy_gpu = stream.clone_dtoh(&sy_dev)?;
    stream.synchronize()?;
    let sy_cpu = cpu_bf16_gemm_nt(&sx_host, &sw_u16, n_rows, shared_inter, hidden);
    let d_shared = diff_bf16(&sy_gpu, &sy_cpu)?;
    println!(
        "{}",
        serde_json::json!({
            "shared_gate_proj_cublaslt": d_shared,
            "cublaslt_workspace_bytes": bf16_gemm.workspace_bytes(),
            "cublaslt_heuristic_workspace_bytes": bf16_gemm.last_heuristic_workspace_bytes(),
        })
    );
    summary.diff("shared_projection", &d_shared);
    if d_shared.rel_l2 > 0.002 {
        return Err(RuntimeError::Verification(format!(
            "cuBLASLt BF16 rel_l2 {} > 0.002",
            d_shared.rel_l2
        )));
    }
    ctx.check_err()?;
    println!("GEMM_SMOKE_OK");
    Ok(())
}

/// Replays saved `mlp.experts` and `mlp.shared_expert` reference cases from `<ref_dir>` against
/// `tolerance.json` on the specified layers.
pub fn replay_reference_mlp_blocks(
    checkpoint_dir: &Path,
    ref_dir: &Path,
    layers: &[usize],
    gpu_ordinal: usize,
    summary: &mut crate::summary::Summary,
) -> Result<()> {
    let (config, manifest) = Manifest::read(checkpoint_dir, Identity::default())?;
    let hidden = config.text_config.hidden_size as usize;
    let report: RunReport = serde_json::from_slice(&fs::read(ref_dir.join("run.json"))?)?;
    let tol: ToleranceFile = serde_json::from_slice(&fs::read(ref_dir.join("tolerance.json"))?)?;
    let exp_lim = tol
        .blocks
        .get("experts.out")
        .and_then(|b| b.limit.as_ref())
        .ok_or_else(|| RuntimeError::Invalid("tolerance.json missing experts.out limit".into()))?;
    let shared_lim = tol
        .blocks
        .get("shared_expert.out")
        .and_then(|b| b.limit.as_ref())
        .ok_or_else(|| {
            RuntimeError::Invalid("tolerance.json missing shared_expert.out limit".into())
        })?;
    let gate_lim = tol
        .blocks
        .get("shared_expert.gate")
        .and_then(|b| b.limit.as_ref())
        .ok_or_else(|| {
            RuntimeError::Invalid("tolerance.json missing shared_expert.gate limit".into())
        })?;

    let ctx = CudaContext::new(gpu_ordinal)?;
    let stream = ctx.new_stream()?;
    let mut bf16_gemm = Bf16Gemm::new(stream.clone())?;
    let fp8_gemm = Fp8BlockGemm::new(&ctx, stream.clone())?;

    let mut worst_exp_rel = 0.0f64;
    let mut worst_shared_rel = 0.0f64;
    let mut worst_exp_peak = 0.0f64;
    let mut worst_shared_peak = 0.0f64;
    let mut worst_gate_rel = 0.0f64;
    let mut total_cases = 0usize;

    let max_prompt_tokens = report
        .run
        .prompts
        .iter()
        .map(|p| p.ids.len())
        .max()
        .unwrap_or(128);
    let mut windows = crate::weights::ReplayWindows::new(checkpoint_dir, &manifest, &stream)
        .with_tokens(max_prompt_tokens.clamp(128, crate::model::PREFILL_CHUNK));
    for &layer in layers {
        if layer >= report.run.layers {
            return Err(RuntimeError::Invalid(format!(
                "layer {layer} out of range (run has {})",
                report.run.layers
            )));
        }

        let pool = windows.layer(layer)?;
        let workspace = crate::workspace::Workspace::new(&pool)?;
        let _guard = workspace.enter();
        let experts = crate::decoder::Experts::load(&pool, layer)?;
        for prompt in &report.run.prompts {
            for step in ["prefill", "decode"] {
                let path = ref_dir
                    .join(&prompt.name)
                    .join(step)
                    .join(format!("layer_{layer:02}.safetensors"));
                let mut saved = SavedTensors::open(&path)?;
                let at = format!("layers.{layer}.");

                // 1. Routed experts replay (chunked by PREFILL_CHUNK so 16K/64K fits workspace).
                let (_, exp_in) = saved.read_bf16(&format!("{at}mlp.experts.in.0"))?;

                let (idx_shape, idx_i64) = saved.read_i64(&format!("{at}mlp.experts.in.1"))?;
                let top_k = idx_shape[1] as usize;
                let idx_i32: Vec<i32> = idx_i64
                    .into_iter()
                    .map(|v| {
                        i32::try_from(v)
                            .map_err(|_| RuntimeError::Invalid(format!("invalid expert ID {v}")))
                    })
                    .collect::<Result<_>>()?;
                let (_, exp_weights) = saved.read_bf16(&format!("{at}mlp.experts.in.2"))?;
                let (_, exp_want) = saved.read_bf16(&format!("{at}mlp.experts.out"))?;
                let n_exp_rows = exp_in.len() / hidden;
                let mut exp_got = Vec::with_capacity(exp_want.len());
                for c0 in (0..n_exp_rows).step_by(crate::model::PREFILL_CHUNK) {
                    let c1 = (c0 + crate::model::PREFILL_CHUNK).min(n_exp_rows);
                    let exp_in_dev = stream.clone_htod(&exp_in[c0 * hidden..c1 * hidden])?;
                    let exp_w_dev = stream.clone_htod(&exp_weights[c0 * top_k..c1 * top_k])?;
                    let exp_out_dev = experts.routed(
                        &fp8_gemm,
                        &exp_in_dev,
                        &idx_i32[c0 * top_k..c1 * top_k],
                        &exp_w_dev,
                        top_k,
                    )?;
                    exp_got.extend(stream.clone_dtoh(&exp_out_dev)?);
                }
                stream.synchronize()?;
                let d_exp = diff_bf16(&exp_got, &exp_want)?;
                worst_exp_rel = worst_exp_rel.max(d_exp.rel_l2);
                if d_exp.rel_l2 > exp_lim.rel_l2 || d_exp.peak > exp_lim.max_abs_over_max_ref {
                    return Err(RuntimeError::Verification(format!(
                        "layer {layer} {} {step} experts.out exceeded tolerance: {d_exp:?} > {exp_lim:?}",
                        prompt.name
                    )));
                }

                // 2. Shared expert + gate replay.
                let (_, sh_in) = saved.read_bf16(&format!("{at}mlp.shared_expert.in.0"))?;

                let (_, sh_want) = saved.read_bf16(&format!("{at}mlp.shared_expert.out"))?;
                let (_, sg_want) = saved.read_bf16(&format!("{at}mlp.shared_expert_gate.out"))?;
                let n_sh_rows = sh_in.len() / hidden;
                let mut sh_got = Vec::with_capacity(sh_want.len());
                let mut sg_got = Vec::with_capacity(sg_want.len());
                for c0 in (0..n_sh_rows).step_by(crate::model::PREFILL_CHUNK) {
                    let c1 = (c0 + crate::model::PREFILL_CHUNK).min(n_sh_rows);
                    let sh_in_dev = stream.clone_htod(&sh_in[c0 * hidden..c1 * hidden])?;
                    let (sdown, sgate_out) =
                        experts.shared(&mut bf16_gemm, &fp8_gemm, &sh_in_dev)?;
                    sh_got.extend(stream.clone_dtoh(&sdown)?);
                    sg_got.extend(stream.clone_dtoh(&sgate_out)?);
                }
                stream.synchronize()?;

                let d_sh = diff_bf16(&sh_got, &sh_want)?;
                let d_sg = diff_bf16(&sg_got, &sg_want)?;
                worst_shared_rel = worst_shared_rel.max(d_sh.rel_l2);
                worst_exp_peak = worst_exp_peak.max(d_exp.peak);
                worst_shared_peak = worst_shared_peak.max(d_sh.peak);
                worst_gate_rel = worst_gate_rel.max(d_sg.rel_l2);
                if d_sh.rel_l2 > shared_lim.rel_l2 || d_sh.peak > shared_lim.max_abs_over_max_ref {
                    return Err(RuntimeError::Verification(format!(
                        "layer {layer} {} {step} shared_expert.out exceeded tolerance: {d_sh:?} > {shared_lim:?}",
                        prompt.name
                    )));
                }
                if d_sg.rel_l2 > gate_lim.rel_l2 || d_sg.peak > gate_lim.max_abs_over_max_ref {
                    return Err(RuntimeError::Verification(format!(
                        "layer {layer} {} {step} shared_expert_gate.out exceeded tolerance: {d_sg:?} > {gate_lim:?}",
                        prompt.name
                    )));
                }

                summary.diff("experts", &d_exp);
                summary.diff("shared", &d_sh);
                summary.diff("gate", &d_sg);
                total_cases += 1;
            }
        }
        println!(
            "layer {layer}: replayed {} cases | worst experts rel_l2={worst_exp_rel:.6} (limit {:.6}) | worst shared rel_l2={worst_shared_rel:.6} (limit {:.6})",
            report.run.prompts.len() * 2,
            exp_lim.rel_l2,
            shared_lim.rel_l2
        );
    }

    if total_cases == 0 {
        return Err(RuntimeError::Verification("empty replay".into()));
    }
    ctx.check_err()?;
    println!(
        "REPLAY_OK cases={total_cases} worst_experts_rel_l2={worst_exp_rel:.6} worst_shared_rel_l2={worst_shared_rel:.6} experts_peak={worst_exp_peak:.8} shared_peak={worst_shared_peak:.8} gate_rel_l2={worst_gate_rel:.8}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemm::{cpu_routed_experts_emulated, cpu_swiglu_bf16};
    use rllm_checkpoint::fp8::f32_to_fp8_e4m3_rne;
    use rllm_checkpoint::qwen4::Config;
    use rllm_checkpoint::safetensors::tensor_bytes;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let p = std::env::temp_dir().join(format!(
                "rllm-replay-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_st(path: &Path, items: Vec<(&str, &str, Vec<u64>, Vec<u8>)>) {
        let mut header: BTreeMap<String, Value> = BTreeMap::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in items {
            let begin = payload.len();
            payload.extend_from_slice(&bytes);
            header.insert(
                name.to_owned(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, payload.len()]}),
            );
        }
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut raw = (hbytes.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(&hbytes);
        raw.extend_from_slice(&payload);
        fs::write(path, raw).unwrap();
    }

    #[test]
    fn diff_bf16_computes_rel_l2_and_peak() {
        let a = vec![f32_to_bf16_rne(1.0), f32_to_bf16_rne(2.0)];
        let b = vec![f32_to_bf16_rne(1.0), f32_to_bf16_rne(2.0)];
        let d = diff_bf16(&a, &b).unwrap();
        assert_eq!(d.max_abs, 0.0);
        assert_eq!(d.rel_l2, 0.0);
        assert_eq!(d.peak, 0.0);
    }

    #[test]
    #[ignore = "requires one CUDA GPU, cuBLASLt, and NVRTC"]
    fn smoke_and_replay_synthetic_checkpoint_on_gpu() {
        let ckpt = TempDir::new();
        let ref_dir = TempDir::new();
        let cfg_json = json!({
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "vocab_size": 256, "hidden_size": 128, "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "max_position_embeddings": 4096, "hc_count": 2, "hc_lowrank": 8, "head_dim": 16,
                "num_attention_heads": 4, "num_key_value_heads": 2,
                "rope_parameters": {"partial_rotary_factor": 0.25},
                "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
                "indexer_compress_ratio": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8,
                "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 8,
                "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128, "ple_layer_ids": [2], "ple_embed_dim": 64,
                "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
                "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 4
            },
            "quantization_config": {
                "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]
            }
        });
        let parsed = Config::parse(cfg_json.to_string().as_bytes()).unwrap();
        let ple_prefix = "model.language_model.layers.1.ple.ple_embedding.";
        let rows_per_shard = 10u64;
        let words = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };

        let mut shard_header: BTreeMap<String, Value> = BTreeMap::new();
        let mut shard_payload = Vec::new();
        let mut weight_map = BTreeMap::new();
        let mut stored_tensors: HashMap<String, Vec<u8>> = HashMap::new();

        for (i, t) in parsed.text_tensors(rows_per_shard).into_iter().enumerate() {
            let dtype_str = serde_json::to_value(t.dtype).unwrap();
            let bytes = tensor_bytes(t.dtype, &t.shape).unwrap() as usize;
            let content = match t.name.strip_prefix(ple_prefix) {
                Some("layer_multipliers") => words(&[3, 5, 7]),
                Some("ngram_heads_vocab_sizes") => words(&[5, 7, 11, 13]),
                Some("ngram_heads_offsets") => words(&[0, 5, 12, 23]),
                Some("ngram_embedding.weight_scale") => 0x4000u16.to_le_bytes().to_vec(),
                _ => match t.dtype {
                    Dtype::F32 if t.name.ends_with(".weight_scale_inv") => {
                        let count = bytes / 4;
                        (0..count)
                            .flat_map(|k| (0.125f32 * ((k % 3) + 1) as f32).to_le_bytes())
                            .collect()
                    }
                    Dtype::F8E4M3 => (0..bytes)
                        .map(|k| f32_to_fp8_e4m3_rne((((i + k) % 13) as f32 - 6.0) * 0.25))
                        .collect(),
                    Dtype::Bf16 => (0..bytes / 2)
                        .flat_map(|k| {
                            f32_to_bf16_rne((((i + k) % 17) as f32 - 8.0) * 0.0625).to_le_bytes()
                        })
                        .collect(),
                    _ => vec![0u8; bytes],
                },
            };
            stored_tensors.insert(t.name.clone(), content.clone());
            let begin = shard_payload.len();
            shard_payload.extend_from_slice(&content);
            shard_header.insert(
                t.name.clone(),
                json!({"dtype": dtype_str, "shape": t.shape, "data_offsets": [begin, shard_payload.len()]}),
            );
            weight_map.insert(t.name, "model-0.safetensors".to_owned());
        }
        let hbytes = serde_json::to_vec(&shard_header).unwrap();
        let mut raw = (hbytes.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(&hbytes);
        raw.extend_from_slice(&shard_payload);
        fs::write(ckpt.0.join("model-0.safetensors"), raw).unwrap();
        let index =
            json!({"metadata": {"total_size": shard_payload.len()}, "weight_map": weight_map});
        fs::write(
            ckpt.0.join("model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();
        fs::write(ckpt.0.join("config.json"), cfg_json.to_string()).unwrap();

        // Write synthetic reference directory (`run.json`, `tolerance.json`, and `layer_00.safetensors`).
        fs::write(
            ref_dir.0.join("run.json"),
            json!({"run": {"layers": 2, "prompts": [{"name": "p0", "ids": [1, 2]}]}}).to_string(),
        )
        .unwrap();
        fs::write(
            ref_dir.0.join("tolerance.json"),
            json!({
                "blocks": {
                    "experts.out": {"limit": {"rel_l2": 0.0024, "max_abs_over_max_ref": 0.0124}},
                    "shared_expert.out": {"limit": {"rel_l2": 0.0113, "max_abs_over_max_ref": 0.037}},
                    "shared_expert.gate": {"limit": {"rel_l2": 0.001, "max_abs_over_max_ref": 0.001}}
                }
            })
            .to_string(),
        )
        .unwrap();

        let (hidden, inter) = (128usize, 128usize);
        let exp_data = |e: usize, proj: &str| -> (Vec<u8>, Vec<f32>) {
            let p = format!("model.language_model.layers.0.mlp.experts.{e}.{proj}");
            let w = stored_tensors[&format!("{p}.weight")].clone();
            let s = bytes_to_f32(&stored_tensors[&format!("{p}.weight_scale_inv")]);
            (w, s)
        };
        let gates: Vec<_> = (0..2).map(|e| exp_data(e, "gate_proj")).collect();
        let ups: Vec<_> = (0..2).map(|e| exp_data(e, "up_proj")).collect();
        let downs: Vec<_> = (0..2).map(|e| exp_data(e, "down_proj")).collect();
        let gate_refs: Vec<_> = gates
            .iter()
            .map(|(w, s)| (w.as_slice(), s.as_slice()))
            .collect();
        let up_refs: Vec<_> = ups
            .iter()
            .map(|(w, s)| (w.as_slice(), s.as_slice()))
            .collect();
        let down_refs: Vec<_> = downs
            .iter()
            .map(|(w, s)| (w.as_slice(), s.as_slice()))
            .collect();

        let sw_gate = bytes_to_u16(
            &stored_tensors["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"],
        );
        let sw_up = bytes_to_u16(
            &stored_tensors["model.language_model.layers.0.mlp.shared_expert.up_proj.weight"],
        );
        let sw_down = bytes_to_u16(
            &stored_tensors["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"],
        );
        let sw_logit = bytes_to_u16(
            &stored_tensors["model.language_model.layers.0.mlp.shared_expert_gate.weight"],
        );

        for (step, n_tok) in [("prefill", 5usize), ("decode", 1usize)] {
            let step_dir = ref_dir.0.join("p0").join(step);
            fs::create_dir_all(&step_dir).unwrap();
            let act: Vec<u16> = (0..n_tok * hidden)
                .map(|k| f32_to_bf16_rne(((k % 19) as f32 - 9.0) * 0.125))
                .collect();
            let topk_idx: Vec<usize> = (0..n_tok).map(|t| t % 2).collect();
            let topk_idx_i64: Vec<i64> = topk_idx.iter().map(|&v| v as i64).collect();
            let topk_w = vec![f32_to_bf16_rne(0.75); n_tok];

            let exp_want = cpu_routed_experts_emulated(
                &act, &topk_idx, &topk_w, &gate_refs, &up_refs, &down_refs, n_tok, 1, hidden, inter,
            );
            let sg = cpu_bf16_gemm_nt(&act, &sw_gate, n_tok, inter, hidden);
            let su = cpu_bf16_gemm_nt(&act, &sw_up, n_tok, inter, hidden);
            let smid = cpu_swiglu_bf16(&sg, &su);
            let sh_want = cpu_bf16_gemm_nt(&smid, &sw_down, n_tok, hidden, inter);
            let sg_want = cpu_bf16_gemm_nt(&act, &sw_logit, n_tok, 1, hidden);

            let to_bytes_u16 =
                |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            write_st(
                &step_dir.join("layer_00.safetensors"),
                vec![
                    (
                        "layers.0.mlp.experts.in.0",
                        "BF16",
                        vec![n_tok as u64, hidden as u64],
                        to_bytes_u16(&act),
                    ),
                    (
                        "layers.0.mlp.experts.in.1",
                        "I64",
                        vec![n_tok as u64, 1],
                        words(&topk_idx_i64),
                    ),
                    (
                        "layers.0.mlp.experts.in.2",
                        "BF16",
                        vec![n_tok as u64, 1],
                        to_bytes_u16(&topk_w),
                    ),
                    (
                        "layers.0.mlp.experts.out",
                        "BF16",
                        vec![n_tok as u64, hidden as u64],
                        to_bytes_u16(&exp_want),
                    ),
                    (
                        "layers.0.mlp.shared_expert.in.0",
                        "BF16",
                        vec![n_tok as u64, hidden as u64],
                        to_bytes_u16(&act),
                    ),
                    (
                        "layers.0.mlp.shared_expert.out",
                        "BF16",
                        vec![n_tok as u64, hidden as u64],
                        to_bytes_u16(&sh_want),
                    ),
                    (
                        "layers.0.mlp.shared_expert_gate.out",
                        "BF16",
                        vec![n_tok as u64, 1],
                        to_bytes_u16(&sg_want),
                    ),
                ],
            );
        }

        smoke_real_checkpoint_layer0(&ckpt.0, 0, &mut Default::default()).unwrap();
        replay_reference_mlp_blocks(&ckpt.0, &ref_dir.0, &[0], 0, &mut Default::default()).unwrap();
    }
}
