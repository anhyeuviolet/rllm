//! `rllm-smoke-gemm`: smoke suite for cuBLASLt BF16 and NVRTC FP8 block-128x128 MoE kernels.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use rllm_checkpoint::fp8::{f32_to_bf16_rne, f32_to_fp8_e4m3_rne};
use rllm_runtime::gemm::{
    Bf16Gemm, Fp8BlockGemm, cpu_bf16_gemm_nt, cpu_fp8_block128_emulated_nt,
    cpu_fp8_block128_noact_nt, cpu_routed_experts_emulated,
};
use rllm_runtime::replay::{diff_bf16, replay_reference_mlp_blocks, smoke_real_checkpoint_layer0};

const HELP: &str = "rllm-smoke-gemm [OPTIONS]
  --self-test           Run synthetic BF16 + FP8 block-128x128 + routed-MoE checks on GPU
  --checkpoint <DIR>    Run real Layer 0 Expert 0 + Shared Expert smoke on checkpoint
  --ref-dir <DIR>       Replay saved reference mlp.experts & mlp.shared_expert against tolerance.json
  --layers <LIST>       Comma-separated layer indices for --ref-dir (default 0,1,2,3)
  --gpu <ORDINAL>       CUDA device ordinal (default 0)
  --summary <FILE>       Write JSON metrics
  -h, --help            Show this help";

struct Args {
    self_test: bool,
    checkpoint: Option<PathBuf>,
    ref_dir: Option<PathBuf>,
    layers: Vec<usize>,
    gpu: usize,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Args>, String> {
    let (mut self_test, mut checkpoint, mut ref_dir) = (false, None, None);
    let mut layers = vec![0usize, 1, 2, 3];
    let mut gpu = 0usize;

    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag.as_str() {
            "--self-test" => self_test = true,
            "--checkpoint" => checkpoint = Some(PathBuf::from(value()?)),
            "--ref-dir" => ref_dir = Some(PathBuf::from(value()?)),
            "--layers" => {
                layers = value()?
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("Invalid layer index {s}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--gpu" => {
                gpu = value()?
                    .parse()
                    .map_err(|_| "Invalid integer for --gpu".to_string())?
            }
            "-h" | "--help" => return Ok(None),
            _ => return Err(format!("Unknown flag {flag}. Try --help.")),
        }
    }
    if !self_test && checkpoint.is_none() {
        return Err("Pass --self-test or --checkpoint <DIR>. Try --help.".into());
    }
    if ref_dir.is_some() && checkpoint.is_none() {
        return Err("--ref-dir requires --checkpoint <DIR>.".into());
    }
    Ok(Some(Args {
        self_test,
        checkpoint,
        ref_dir,
        layers,
        gpu,
    }))
}

fn run_self_test(
    gpu: usize,
    summary: &mut rllm_runtime::summary::Summary,
) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(gpu)?;
    let info = rllm_cuda::GpuDeviceInfo::probe(&ctx, gpu)?;
    println!(
        "CUDA{} {} | sm_{}{} | {:.2} GiB free",
        info.ordinal,
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        info.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let stream = ctx.new_stream()?;
    let mut bf16 = Bf16Gemm::new(stream.clone())?;
    let fp8 = Fp8BlockGemm::new(&ctx, stream.clone())?;

    // 1. Qwen4-dimensioned BF16 cuBLASLt GEMM (M=17, N=512, K=2048).
    let (m, n, k) = (17usize, 512usize, 2048usize);
    let x_host: Vec<u16> = (0..m * k)
        .map(|i| {
            let r = i / k;
            let c = i % k;
            let v = (((i * 19) % 31) as f32 - 15.0) * 0.03125;
            f32_to_bf16_rne(if c == 0 && r % 2 == 0 { v * 32.0 } else { v })
        })
        .collect();
    let w_bf16_host: Vec<u16> = (0..n * k)
        .map(|i| f32_to_bf16_rne((((i * 23) % 29) as f32 - 14.0) * 0.015625))
        .collect();

    let x_dev = stream.clone_htod(&x_host)?;
    let w_bf16_dev = stream.clone_htod(&w_bf16_host)?;
    let mut y_bf16_dev = stream.alloc_zeros::<u16>(m * n)?;
    bf16.matmul_nt(&x_dev, &w_bf16_dev, &mut y_bf16_dev, m, n, k)?;
    let y_bf16_gpu = stream.clone_dtoh(&y_bf16_dev)?;
    stream.synchronize()?;
    let y_bf16_cpu = cpu_bf16_gemm_nt(&x_host, &w_bf16_host, m, n, k);
    let d_bf16 = diff_bf16(&y_bf16_gpu, &y_bf16_cpu)?;
    summary.diff("synthetic.bf16", &d_bf16);
    println!(
        "self_test bf16_cublaslt: rel_l2={:.6} max_abs={:.6} ws={} B",
        d_bf16.rel_l2,
        d_bf16.max_abs,
        bf16.last_heuristic_workspace_bytes()
    );
    if d_bf16.rel_l2 >= 0.001 {
        return Err(format!("cuBLASLt BF16 rel_l2 too high: {d_bf16:?}").into());
    }

    // 2. Single FP8 block-128x128 GEMM + noact control check.
    let w_fp8_host: Vec<u8> = (0..n * k)
        .map(|i| f32_to_fp8_e4m3_rne((((i * 13) % 27) as f32 - 13.0) * 0.25))
        .collect();
    let ws_host: Vec<f32> = (0..(n / 128) * (k / 128))
        .map(|i| 0.0625 * ((i % 5) + 1) as f32)
        .collect();
    let w_fp8_dev = stream.clone_htod(&w_fp8_host)?;
    let ws_dev = stream.clone_htod(&ws_host)?;
    let mut y_fp8_dev = stream.alloc_zeros::<u16>(m * n)?;
    fp8.matmul_bf16(&x_dev, &w_fp8_dev, &ws_dev, &mut y_fp8_dev, m, n, k)?;
    let y_fp8_gpu = stream.clone_dtoh(&y_fp8_dev)?;
    let mut y_noact_dev = stream.alloc_zeros::<u16>(m * n)?;
    fp8.matmul_noact_bf16(&x_dev, &w_fp8_dev, &ws_dev, &mut y_noact_dev, m, n, k)?;
    let y_noact_gpu = stream.clone_dtoh(&y_noact_dev)?;
    stream.synchronize()?;

    let y_fp8_cpu = cpu_fp8_block128_emulated_nt(&x_host, &w_fp8_host, &ws_host, m, n, k);
    let y_noact_cpu = cpu_fp8_block128_noact_nt(&x_host, &w_fp8_host, &ws_host, m, n, k);
    let d_fp8 = diff_bf16(&y_fp8_gpu, &y_fp8_cpu)?;
    summary.diff("synthetic.fp8", &d_fp8);
    let d_noact_cpu = diff_bf16(&y_noact_gpu, &y_noact_cpu)?;
    summary.diff("synthetic.noact_cpu", &d_noact_cpu);
    println!(
        "self_test fp8_block128: rel_l2={:.6} max_abs={:.6}",
        d_fp8.rel_l2, d_fp8.max_abs
    );
    if d_fp8.rel_l2 >= 0.0024 {
        return Err(format!("FP8 block128 rel_l2 >= 0.0024: {d_fp8:?}").into());
    }
    if d_noact_cpu.rel_l2 >= 0.0024 {
        return Err(format!("FP8 noact GPU/CPU mismatch: {d_noact_cpu:?}").into());
    }

    // Confirm `noact` diverges visibly when dynamic range differs across a 128-col block.
    // Vary small columns so their contributions do not cancel under periodic W.
    let mut outlier_x = x_host[..k].to_vec();
    outlier_x[0] = f32_to_bf16_rne(8.0);
    let outlier_x_dev = stream.clone_htod(&outlier_x)?;
    let mut out_emu = stream.alloc_zeros::<u16>(n)?;
    let mut out_noact = stream.alloc_zeros::<u16>(n)?;
    fp8.matmul_bf16(&outlier_x_dev, &w_fp8_dev, &ws_dev, &mut out_emu, 1, n, k)?;
    fp8.matmul_noact_bf16(&outlier_x_dev, &w_fp8_dev, &ws_dev, &mut out_noact, 1, n, k)?;
    let emu_h = stream.clone_dtoh(&out_emu)?;
    let noact_h = stream.clone_dtoh(&out_noact)?;
    stream.synchronize()?;
    let d_gate = diff_bf16(&noact_h, &emu_h)?;
    println!(
        "self_test noact_vs_actquant_outlier: rel_l2={:.6}",
        d_gate.rel_l2
    );
    if d_gate.rel_l2 <= 0.0024 {
        return Err(format!("noact control did not exceed 0.0024 gate: {d_gate:?}").into());
    }

    // 3. Multi-expert routed MoE (T=8, top_k=4, E=8, H=256, I=128) against CPU emulated reference.
    let (tokens, top_k, num_exp, h_dim, i_dim) = (8usize, 4usize, 8usize, 256usize, 128usize);
    let moe_x: Vec<u16> = (0..tokens * h_dim)
        .map(|i| f32_to_bf16_rne((((i * 17) % 23) as f32 - 11.0) * 0.0625))
        .collect();
    let topk_idx: Vec<i32> = (0..tokens * top_k)
        .map(|i| ((i * 3 + 1) % num_exp) as i32)
        .collect();
    let topk_idx_usize: Vec<usize> = topk_idx.iter().map(|&v| v as usize).collect();
    let topk_w: Vec<u16> = (0..tokens * top_k)
        .map(|i| f32_to_bf16_rne(0.125 + 0.0625 * (i % top_k) as f32))
        .collect();

    let mut g_w_h = Vec::new();
    let mut g_s_h = Vec::new();
    let mut u_w_h = Vec::new();
    let mut u_s_h = Vec::new();
    let mut d_w_h = Vec::new();
    let mut d_s_h = Vec::new();
    let mut g_w_d = Vec::new();
    let mut g_s_d = Vec::new();
    let mut u_w_d = Vec::new();
    let mut u_s_d = Vec::new();
    let mut d_w_d = Vec::new();
    let mut d_s_d = Vec::new();

    for e in 0..num_exp {
        let mk_w = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            (0..rows * cols)
                .map(|j| f32_to_fp8_e4m3_rne((((j + e * 7 + seed) % 19) as f32 - 9.0) * 0.25))
                .collect()
        };
        let mk_s = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            vec![0.0625 * ((e + seed) % 3 + 1) as f32; (rows / 128) * (cols / 128)]
        };
        let (gw, gs) = (mk_w(i_dim, h_dim, 1), mk_s(i_dim, h_dim, 1));
        let (uw, us) = (mk_w(i_dim, h_dim, 2), mk_s(i_dim, h_dim, 2));
        let (dw, ds) = (mk_w(h_dim, i_dim, 3), mk_s(h_dim, i_dim, 3));
        g_w_d.push(stream.clone_htod(&gw)?);
        g_s_d.push(stream.clone_htod(&gs)?);
        u_w_d.push(stream.clone_htod(&uw)?);
        u_s_d.push(stream.clone_htod(&us)?);
        d_w_d.push(stream.clone_htod(&dw)?);
        d_s_d.push(stream.clone_htod(&ds)?);
        g_w_h.push(gw);
        g_s_h.push(gs);
        u_w_h.push(uw);
        u_s_h.push(us);
        d_w_h.push(dw);
        d_s_h.push(ds);
    }

    use cudarc::driver::DevicePtr;
    let ptrs_u8 = |v: &[cudarc::driver::CudaSlice<u8>]| -> Result<_, Box<dyn std::error::Error>> {
        let p: Vec<u64> = v.iter().map(|s| s.device_ptr(&stream).0).collect();
        Ok(stream.clone_htod(&p)?)
    };
    let ptrs_f32 = |v: &[cudarc::driver::CudaSlice<f32>]| -> Result<_, Box<dyn std::error::Error>> {
        let p: Vec<u64> = v.iter().map(|s| s.device_ptr(&stream).0).collect();
        Ok(stream.clone_htod(&p)?)
    };
    let gw_p = ptrs_u8(&g_w_d)?;
    let gs_p = ptrs_f32(&g_s_d)?;
    let uw_p = ptrs_u8(&u_w_d)?;
    let us_p = ptrs_f32(&u_s_d)?;
    let dw_p = ptrs_u8(&d_w_d)?;
    let ds_p = ptrs_f32(&d_s_d)?;

    let moe_x_dev = stream.clone_htod(&moe_x)?;
    let topk_w_dev = stream.clone_htod(&topk_w)?;
    let moe_out_dev = fp8.run_routed_experts(
        &moe_x_dev,
        &topk_idx,
        &topk_w_dev,
        &gw_p,
        &gs_p,
        &uw_p,
        &us_p,
        &dw_p,
        &ds_p,
        tokens,
        top_k,
        h_dim,
        i_dim,
    )?;
    let moe_gpu = stream.clone_dtoh(&moe_out_dev)?;
    stream.synchronize()?;

    let g_refs: Vec<(&[u8], &[f32])> = g_w_h
        .iter()
        .zip(&g_s_h)
        .map(|(w, s)| (w.as_slice(), s.as_slice()))
        .collect();
    let u_refs: Vec<(&[u8], &[f32])> = u_w_h
        .iter()
        .zip(&u_s_h)
        .map(|(w, s)| (w.as_slice(), s.as_slice()))
        .collect();
    let d_refs: Vec<(&[u8], &[f32])> = d_w_h
        .iter()
        .zip(&d_s_h)
        .map(|(w, s)| (w.as_slice(), s.as_slice()))
        .collect();
    let moe_cpu = cpu_routed_experts_emulated(
        &moe_x,
        &topk_idx_usize,
        &topk_w,
        &g_refs,
        &u_refs,
        &d_refs,
        tokens,
        top_k,
        h_dim,
        i_dim,
    );
    let d_moe = diff_bf16(&moe_gpu, &moe_cpu)?;
    summary.diff("synthetic.moe", &d_moe);
    println!(
        "self_test routed_experts_moe: rel_l2={:.6} max_abs={:.6}",
        d_moe.rel_l2, d_moe.max_abs
    );
    if d_moe.rel_l2 >= 0.0024 {
        return Err(format!("routed MoE rel_l2 >= 0.0024: {d_moe:?}").into());
    }

    let _ = Arc::strong_count(&ctx);
    ctx.check_err()?;
    println!("SELF_TEST_OK");
    Ok(())
}

fn main() -> ExitCode {
    let (mut summary, rest) = match rllm_runtime::summary::Summary::arguments() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let args = match parse(rest.into_iter()) {
        Ok(Some(a)) => a,
        Ok(None) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    let result: Result<(), Box<dyn std::error::Error>> = (|| {
        if args.self_test {
            run_self_test(args.gpu, &mut summary)?;
        }
        if let Some(ckpt) = &args.checkpoint {
            smoke_real_checkpoint_layer0(ckpt, args.gpu, &mut summary)?;
            if let Some(ref_dir) = &args.ref_dir {
                replay_reference_mlp_blocks(ckpt, ref_dir, &args.layers, args.gpu, &mut summary)?;
            }
        }
        Ok(())
    })();

    if let Err(err) = result {
        eprintln!("rllm-smoke-gemm failed: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = summary.write() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
