//! Compare CPU gather with a best-case, all-hit secondary GPU row cache.
//! Both send raw E4M3 to the same scaling kernel on the main card.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use rllm_checkpoint::{
    manifest::{Identity, Manifest},
    ngram::NgramHistory,
    ple::{MappedPleTable, PleRowSource},
};
use rllm_cuda::{GpuDeviceInfo, compile_cuda_source};
use rllm_runtime::kernels::RUNTIME_CUDA_SRC;
use std::{collections::HashMap, path::PathBuf, time::Instant};

const GATHER: &str = r#"
extern "C" __global__ void gather(const unsigned int* slots, const unsigned int* rows,
                                 unsigned int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = rows[slots[i / 32] * 32 + i % 32];
}
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [dir, file] = args.as_slice() else {
        return Err("rllm-ple-speed CHECKPOINT PROMPT_IDS.json".into());
    };
    let (_, manifest) = Manifest::read(dir, Identity::default())?;
    let table = MappedPleTable::open(dir, &manifest)?;
    let tokens: Vec<i64> = serde_json::from_slice(&std::fs::read(file)?)?;
    if tokens.len() < 4096 || table.table().row_bytes != 128 || table.table().head_rows.len() != 16
    {
        return Err("need 4096 tokens and 16 rows of 128 bytes per token".into());
    }
    let mut history = NgramHistory::from_table(
        1,
        table.table(),
        manifest.config.text_config.eos_token_id_or_default(),
    )?;
    let ids = history.step(0, table.table(), &tokens[..4096])?;
    let mut slots = HashMap::new();
    let mut unique = Vec::new();
    let lookup: Vec<u32> = ids
        .iter()
        .map(|&id| {
            *slots.entry(id).or_insert_with(|| {
                unique.push(id);
                (unique.len() - 1) as u32
            })
        })
        .collect();
    let mut raw = vec![0u8; unique.len() * 128];
    table.gather_raw_rows(&unique, &mut raw)?;
    let first = CudaContext::new(0)?;
    let second = CudaContext::new(1)?;
    let (main, peer) = if first.name()?.contains("5070 Ti") {
        (second, first)
    } else {
        (first, second)
    };
    println!(
        "main={} peer={} unique={}",
        main.name()?,
        peer.name()?,
        unique.len()
    );
    let a = main.new_stream()?;
    let b = peer.new_stream()?;
    let rows = b.clone_htod(&raw)?;
    let gather = peer
        .load_module(compile_cuda_source(
            GATHER,
            GpuDeviceInfo::probe(&peer, peer.ordinal())?.compute_capability,
        )?)?
        .load_function("gather")?;
    let scale = main
        .load_module(compile_cuda_source(
            RUNTIME_CUDA_SRC,
            GpuDeviceInfo::probe(&main, main.ordinal())?.compute_capability,
        )?)?
        .load_function("ple_fp8_scale_to_bf16")?;
    for n in [1, 256] {
        let len = n * 2048;
        let mut host = vec![0u8; len];
        let mut index = b.alloc_zeros::<u32>(n * 16)?;
        let mut packed = b.alloc_zeros::<u8>(len)?;
        let mut input = a.alloc_zeros::<u8>(len)?;
        let mut output = a.alloc_zeros::<u16>(len)?;
        let mut expected = vec![0u16; len];
        let weight = table.weight_scale_bf16();
        let count = len as u64;
        let mut samples = [Vec::new(), Vec::new()];
        for i in 0..128 {
            let range = (i * n % 4096) * 16..(i * n % 4096 + n) * 16;
            let batch = &ids[range.clone()];
            table.gather_scaled_bf16(batch, &mut expected)?;
            for path in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                if path == 0 {
                    table.gather_raw_rows(batch, &mut host)?;
                    a.memcpy_htod(&host, &mut input)?;
                } else {
                    b.memcpy_htod(&lookup[range.clone()], &mut index)?;
                    // SAFETY: each row has 32 u32s, all indices point into rows.
                    // 512 words/token is an exact multiple of the 256-thread block.
                    unsafe {
                        b.launch_builder(&gather)
                            .arg(&index)
                            .arg(&rows)
                            .arg(&mut packed)
                            .launch(LaunchConfig {
                                grid_dim: ((len / 1024) as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    a.memcpy_dtod(&packed, &mut input)?;
                }
                // SAFETY: input/output have count elements and the scale is BF16.
                unsafe {
                    a.launch_builder(&scale)
                        .arg(&input)
                        .arg(&mut output)
                        .arg(&weight)
                        .arg(&count)
                        .launch(LaunchConfig::for_num_elems(len as u32))?;
                }
                a.synchronize()?;
                let elapsed = start.elapsed();
                if i >= 8 {
                    samples[path].push(elapsed);
                }
                if a.clone_dtoh(&output)? != expected {
                    return Err("PLE mismatch".into());
                }
            }
        }
        for (name, mut times) in ["cpu", "peer"].into_iter().zip(samples) {
            times.sort_unstable();
            println!(
                "PLE {name} tokens={n} samples={} p50={:?} p95={:?}",
                times.len(),
                times[60],
                times[113]
            );
        }
    }
    Ok(())
}
