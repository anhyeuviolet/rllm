//! `rllm-loader`: Placement A weight loader, readback hash verifier, and Path A PLE verifier.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use cudarc::driver::{CudaContext, DevicePtr};
use rllm_checkpoint::manifest::{Identity, Manifest};
use rllm_checkpoint::ngram::NgramHistory;
use rllm_checkpoint::placement::{Limits, plan};
use rllm_checkpoint::ple::{MappedPleTable, PleRowSource};
use rllm_checkpoint::safetensors::SavedTensors;
use rllm_cuda::{GpuDeviceInfo, PeerReachability, build_live_topology};
use rllm_pool::TopologyProfile;
use rllm_runtime::loader::{
    CudaLoadBackend, LoadOptions, MockLoadBackend, load_placement_a, plan_layer_subset,
    plan_layer_window, read_manifest_and_placement,
};
use rllm_runtime::replay::RunReport;
use sha2::{Digest, Sha256};

const HELP: &str = "rllm-loader --checkpoint <DIR> [OPTIONS]
  --checkpoint <DIR>     Safetensors checkpoint directory (read-only)
  --manifest-dir <DIR>   Directory with manifest.json and placement.json (optional)
  --source <FILE>        Source lock JSON when computing manifest on the fly
  --ref-dir <DIR>        Optional reference run directory to verify ngram_ids & PLE rows
  --gpu <ORDINAL>        CUDA ordinal (default 0)
  --cpu-only             Use MockLoadBackend instead of CUDA
  --max-layers <N>       Load only layers < N (for small-VRAM peer smoke tests)
  --window-layers <N>    Verify all layers N at a time on a smaller GPU
  --no-verify-hashes     Skip readback SHA-256 verification
  --summary <FILE>       Write JSON metrics
  -h, --help             Show this help";

struct Args {
    checkpoint: PathBuf,
    manifest_dir: Option<PathBuf>,
    source: Option<PathBuf>,
    ref_dir: Option<PathBuf>,
    gpu: usize,
    cpu_only: bool,
    max_layers: Option<usize>,
    verify_hashes: bool,
    window: Option<usize>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Args>, String> {
    let (mut checkpoint, mut manifest_dir, mut source, mut ref_dir) = (None, None, None, None);
    let (mut gpu, mut cpu_only, mut max_layers, mut verify_hashes) = (0usize, false, None, true);
    let mut window = None;
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag.as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(value()?)),
            "--manifest-dir" => manifest_dir = Some(PathBuf::from(value()?)),
            "--source" => source = Some(PathBuf::from(value()?)),
            "--ref-dir" => ref_dir = Some(PathBuf::from(value()?)),
            "--gpu" => {
                gpu = value()?
                    .parse()
                    .map_err(|_| "Invalid integer for --gpu".to_string())?
            }
            "--window-layers" => window = Some(value()?.parse().map_err(|_| "Invalid window")?),
            "--cpu-only" => cpu_only = true,
            "--max-layers" => {
                max_layers = Some(
                    value()?
                        .parse()
                        .map_err(|_| "Invalid integer for --max-layers".to_string())?,
                )
            }
            "--no-verify-hashes" => verify_hashes = false,
            "-h" | "--help" => return Ok(None),
            _ => return Err(format!("Unknown flag {flag}. Try --help.")),
        }
    }
    if window.is_some() && (window == Some(0) || max_layers.is_some() || cpu_only || !verify_hashes)
    {
        return Err("--window-layers requires a positive size, CUDA, all layers and hashes".into());
    }
    Ok(Some(Args {
        window,
        checkpoint: checkpoint.ok_or("--checkpoint is required")?,
        manifest_dir,
        source,
        ref_dir,
        gpu,
        cpu_only,
        max_layers,
        verify_hashes,
    }))
}

fn verify_ple_against_ref(
    ref_dir: &Path,
    ple: &MappedPleTable,
    table: &rllm_checkpoint::qwen4::PleTable,
    eos_token_id: i64,
    summary: &mut rllm_runtime::summary::Summary,
) -> Result<usize, Box<dyn std::error::Error>> {
    let report: RunReport = serde_json::from_slice(&fs::read(ref_dir.join("run.json"))?)?;
    let mut checked_tokens = 0usize;

    for prompt in &report.run.prompts {
        let mut hist = NgramHistory::from_table(1, table, eos_token_id)?;
        for step in ["prefill", "decode"] {
            let inp_path = ref_dir
                .join(&prompt.name)
                .join(step)
                .join("inputs.safetensors");
            let mut inp = SavedTensors::open(&inp_path)?;
            let (_, ids) = inp.read_i64("input_ids")?;
            let row_ids = hist.step(0, table, &ids)?;

            let layer_path = ref_dir
                .join(&prompt.name)
                .join(step)
                .join("layer_01.safetensors");
            let mut saved = SavedTensors::open(&layer_path)?;
            let (_, expected_ids) =
                saved.read_i64("layers.1.ple.ple_embedding.ngram_embedding.in.0")?;
            if !row_ids
                .iter()
                .copied()
                .eq(expected_ids.iter().map(|&id| id as u64))
            {
                return Err(format!("N-gram ID mismatch at {} {step}", prompt.name).into());
            }
            let (_, want_raw) = saved.read_raw("ple.raw_rows")?;
            let (_, want_bf16) = saved.read_bf16("layers.1.ple.ple_embedding.out")?;

            let row_bytes = table.row_bytes as usize;
            let mut got_raw = vec![0u8; row_ids.len() * row_bytes];
            ple.gather_raw_rows(&row_ids, &mut got_raw)?;
            if got_raw != want_raw {
                return Err(format!(
                    "ple.raw_rows mismatch at {} {step} ({} bytes)",
                    prompt.name,
                    want_raw.len()
                )
                .into());
            }

            let mut got_bf16 = vec![0u16; want_bf16.len()];
            ple.scale_raw_to_bf16(&got_raw, &mut got_bf16);
            if got_bf16 != want_bf16 {
                return Err(format!(
                    "layers.1.ple.ple_embedding.out mismatch at {} {step}",
                    prompt.name
                )
                .into());
            }
            summary.exact("ngram_ids", row_ids.len());
            summary.exact("ple_bytes", got_raw.len());
            checked_tokens += ids.len();
        }
    }
    if checked_tokens == 0 {
        return Err("empty PLE reference".into());
    }
    Ok(checked_tokens)
}

fn verify_gpu_ple_stage(
    ref_dir: &Path,
    loaded: &mut rllm_runtime::loader::LoadedPlacementA<CudaLoadBackend>,
) -> Result<usize, Box<dyn std::error::Error>> {
    let report: RunReport = serde_json::from_slice(&fs::read(ref_dir.join("run.json"))?)?;
    let eos_token_id = loaded.manifest.config.text_config.eos_token_id_or_default();
    let table = loaded.manifest.ple_table.clone();
    let stream = loaded.pool.backend().stream().clone();
    let mut checked_tokens = 0usize;

    for prompt in &report.run.prompts {
        loaded.ngram_history = NgramHistory::from_table(1, &table, eos_token_id)?;
        for step in ["prefill", "decode"] {
            let inp_path = ref_dir
                .join(&prompt.name)
                .join(step)
                .join("inputs.safetensors");
            let mut inp = SavedTensors::open(&inp_path)?;
            let (_, ids) = inp.read_i64("input_ids")?;

            let layer_path = ref_dir
                .join(&prompt.name)
                .join(step)
                .join("layer_01.safetensors");
            let mut saved = SavedTensors::open(&layer_path)?;
            let (_, want_bf16) = saved.read_bf16("layers.1.ple.ple_embedding.out")?;

            let dst = stream.alloc_zeros::<u16>(want_bf16.len())?;
            let dst_ptr = {
                let (ptr, _sync) = dst.device_ptr(&stream);
                ptr
            };
            loaded.stage_ple_tokens(&ids, dst_ptr)?;
            let got_bf16 = stream.clone_dtoh(&dst)?;
            stream.synchronize()?;
            if got_bf16 != want_bf16 {
                return Err(
                    format!("GPU stage_ple_tokens mismatch at {} {step}", prompt.name).into(),
                );
            }
            checked_tokens += ids.len();
        }
    }
    if checked_tokens == 0 {
        return Err("empty PLE reference".into());
    }
    Ok(checked_tokens)
}

fn run(
    args: &Args,
    summary: &mut rllm_runtime::summary::Summary,
) -> Result<(), Box<dyn std::error::Error>> {
    let (manifest, placement) = if let Some(dir) = &args.manifest_dir {
        let (manifest, placement) = read_manifest_and_placement(dir)?;
        if placement.plan != "A" {
            return Err("expected placement A".into());
        }
        for file in &manifest.files {
            if let Some(expected) = &file.sha256
                && rllm_checkpoint::manifest::sha256(&args.checkpoint.join(&file.file))?
                    != *expected
            {
                return Err(format!("checkpoint SHA-256 mismatch for {}", file.file).into());
            }
        }
        println!(
            "CHECKPOINT_OK hashes={}",
            manifest.files.iter().filter(|f| f.sha256.is_some()).count()
        );
        (manifest, placement)
    } else {
        let identity = Identity {
            source_lock: args.source.as_deref(),
            hash_shards: false,
        };
        let (config, manifest) = Manifest::read(&args.checkpoint, identity)?;
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let sha = format!("{:x}", Sha256::digest(&manifest_bytes));
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let limits = Limits {
            batch: 1,
            max_input_tokens: 128,
            max_new_tokens: 2,
        };
        let placement = plan(&config, &manifest, sha, limits, &topo)?;
        (manifest, placement)
    };

    let options = LoadOptions {
        verify_readback_hashes: args.verify_hashes,
        max_layers: args.max_layers,
    };

    if args.cpu_only {
        if let Some(ref_dir) = &args.ref_dir {
            let ple = MappedPleTable::open(&args.checkpoint, &manifest)?;
            let tokens = verify_ple_against_ref(
                ref_dir,
                &ple,
                &manifest.ple_table,
                manifest.config.text_config.eos_token_id_or_default(),
                summary,
            )?;
            summary.exact("ple_tokens", tokens);
            println!(
                "PLE_REF_OK tokens={tokens} shards={} files={}",
                ple.shard_count(),
                ple.mapped_file_count()
            );
        }
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let loaded = load_placement_a(
            &args.checkpoint,
            manifest,
            placement,
            &topo,
            MockLoadBackend::new(),
            options,
        )?;
        println!(
            "LOAD_OK mode=cpu copies={} bytes={} verified_hashes={}",
            loaded.summary.copies_loaded,
            loaded.summary.bytes_loaded,
            loaded.summary.verified_hashes
        );
        if args.verify_hashes {
            summary.exact("readback", loaded.summary.verified_hashes);
        }
        let backend = loaded.release()?;
        assert_eq!(backend.active_slab_count(), 0);
        return Ok(());
    }

    let ctx = CudaContext::new(args.gpu)?;
    let info = GpuDeviceInfo::probe(&ctx, args.gpu)?;
    let reach = PeerReachability::probe(args.gpu, args.gpu)?;
    let live_topo = build_live_topology(&info, &info, reach, 64 * TopologyProfile::GIB);
    if let Some(ref_dir) = &args.ref_dir {
        let ple = MappedPleTable::open(&args.checkpoint, &manifest)?;
        let tokens = verify_ple_against_ref(
            ref_dir,
            &ple,
            &manifest.ple_table,
            manifest.config.text_config.eos_token_id_or_default(),
            summary,
        )?;
        summary.exact("ple_tokens", tokens);
        println!(
            "PLE_REF_OK tokens={tokens} shards={} files={}",
            ple.shard_count(),
            ple.mapped_file_count()
        );
    }

    if let Some(width) = args.window {
        let count = manifest.config.text_config.num_hidden_layers;
        let mut remaining: std::collections::HashMap<_, _> = placement
            .copies
            .iter()
            .map(|c| (c.tensor.as_str(), c))
            .collect();
        if remaining.len() != placement.copies.len() || remaining.is_empty() {
            return Err("empty or duplicate placement copies".into());
        }
        let mut bytes = 0u64;
        for first in (0..count).step_by(width) {
            let end = first.saturating_add(width).min(count);
            let (subset, packed) =
                plan_layer_window(&manifest, placement.limits, &live_topo, first..end)?;
            for c in &packed.copies {
                let orig = remaining
                    .remove(c.tensor.as_str())
                    .ok_or("unexpected placement copy")?;
                if (
                    c.file.as_str(),
                    c.file_offset,
                    c.bytes,
                    c.region.as_str(),
                    c.tier,
                ) != (
                    orig.file.as_str(),
                    orig.file_offset,
                    orig.bytes,
                    orig.region.as_str(),
                    orig.tier,
                ) {
                    return Err(format!("copy disagrees with placement A for {}", c.tensor).into());
                }
            }
            let mut loaded = load_placement_a(
                &args.checkpoint,
                subset,
                packed,
                &live_topo,
                CudaLoadBackend::new(ctx.clone())?,
                options,
            )?;
            if first == 0
                && let Some(dir) = &args.ref_dir
            {
                let gpu_tokens = verify_gpu_ple_stage(dir, &mut loaded)?;
                summary.exact("ple_gpu", gpu_tokens);
                println!("PLE_GPU_STAGE_OK tokens={gpu_tokens}");
            }
            let s = &loaded.summary;
            if s.verified_hashes != loaded.placement.copies.len() {
                return Err("incomplete readback".into());
            }
            summary.exact("readback", s.verified_hashes);
            bytes += s.bytes_loaded;
            let stats = loaded.pool.stats();
            let committed = |id| {
                stats
                    .iter()
                    .find(|t| t.tier_id.0 == id)
                    .map_or(0, |t| t.committed_bytes)
            };
            println!(
                "POOL gpu_bytes={} pinned_bytes={}",
                committed(0),
                committed(2)
            );
            println!(
                "WINDOW_OK layers={first}..{end} bytes={} verified_hashes={}",
                s.bytes_loaded, s.verified_hashes
            );
            loaded.release()?;
        }
        if !remaining.is_empty() {
            return Err(format!("{} missing placement copies", remaining.len()).into());
        }
        ctx.check_err()?;
        #[cfg(target_os = "linux")]
        if let Ok(status) = fs::read_to_string("/proc/self/status")
            && let Some(peak) = status.lines().find(|line| line.starts_with("VmHWM:"))
        {
            println!("LOADER_RSS {peak}");
        }
        println!(
            "LOAD_OK gpu={} layers={count} bytes={bytes} verified_hashes={}",
            info.name,
            placement.copies.len()
        );
        return Ok(());
    }
    let backend = CudaLoadBackend::new(ctx.clone())?;

    let (manifest, placement) = match args.max_layers {
        Some(max_l)
            if placement
                .chosen()
                .and_then(|l| l.pool_topology(&live_topo))
                .is_none() =>
        {
            plan_layer_subset(&manifest, placement.limits, &live_topo, max_l)?
        }
        _ => (manifest, placement),
    };

    let mut loaded = load_placement_a(
        &args.checkpoint,
        manifest,
        placement,
        &live_topo,
        backend,
        options,
    )?;
    if let Some(ref_dir) = &args.ref_dir {
        let gpu_tokens = verify_gpu_ple_stage(ref_dir, &mut loaded)?;
        summary.exact("ple_gpu", gpu_tokens);
        println!("PLE_GPU_STAGE_OK tokens={gpu_tokens}");
    }
    println!(
        "LOAD_OK mode=cuda{} ({}) copies={} bytes={} verified_hashes={}",
        info.ordinal,
        info.name,
        loaded.summary.copies_loaded,
        loaded.summary.bytes_loaded,
        loaded.summary.verified_hashes
    );
    if args.verify_hashes {
        summary.exact("readback", loaded.summary.verified_hashes);
    }
    let _ = loaded.release()?;
    ctx.check_err()?;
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
    if let Err(err) = run(&args, &mut summary) {
        eprintln!("rllm-loader failed: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = summary.write() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
