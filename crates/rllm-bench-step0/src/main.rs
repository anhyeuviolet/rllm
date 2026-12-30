//! Offline placement, single-GPU functional checks and the dual-GPU measurements of Step 0, the
//! hardware benchmark that the project began with.
mod compiler;
mod decision;
mod gather;
mod kernels;
#[cfg(test)]
mod page_checks;
mod ping_pong;
#[cfg(test)]
mod plan_checks;
#[cfg(test)]
mod ring_checks;

use cudarc::driver::CudaContext;
use rllm_cuda::{GpuDeviceInfo, PeerReachability, build_live_topology};
use rllm_pool::{
    MockPoolBackend, PageSize, PagedPoolAllocator, PlacementPlanner, Qwen4ModelConfig,
    TopologyProfile,
};
use std::{env, process::ExitCode, sync::Arc};

type Error = Box<dyn std::error::Error>;

/// The size of a run that the Step 0 thresholds were written for.
const FULL_RUN_TABLE_MIB: usize = 1024;
const FULL_RUN_PING_PONG_ITERS: u32 = 2000;
/// Memory in use on a card beyond which another workload is sharing it. The contexts of
/// this process alone took 0.34 GiB on the reference primary.
const IDLE_USED_LIMIT_BYTES: u64 = TopologyProfile::GIB;

const HELP: &str = "rllm-bench-step0 [OPTIONS]
  --plan-only              Offline placement simulation on the reference node. No CUDA required.
  --single-gpu-sim         Functional checks on one GPU. No hardware verdict.
  --gpu0 <ORDINAL>         Primary CUDA device (default 0)
  --gpu1 <ORDINAL>         Peer CUDA device (default 1)
  --table-mib <MiB>        INT4 table size (default 1024, smoke 16)
  --ping-pong-iters <N>    Round trips per path (default 2000, smoke 200)
  -h, --help               Show this help";

#[derive(Debug)]
struct BenchArgs {
    gpu0: usize,
    gpu1: usize,
    table_mib: usize,
    ping_pong_iters: u32,
    single_gpu_sim: bool,
    plan_only: bool,
}

impl BenchArgs {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut gpu0, mut gpu1) = (0, 1);
        let (mut table, mut iters) = (None, None);
        let (mut smoke, mut plan_only) = (false, false);
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("Missing value for {flag}"))?
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid integer for {flag}"))
            };
            match flag.as_str() {
                "--gpu0" => gpu0 = value()?,
                "--gpu1" => gpu1 = value()?,
                "--table-mib" => table = Some(value()?),
                "--ping-pong-iters" => iters = Some(value()?),
                "--single-gpu-sim" => smoke = true,
                "--plan-only" => plan_only = true,
                _ => return Err(format!("Unknown flag {flag}. Try --help.")),
            }
        }
        if smoke && plan_only {
            return Err("Choose either --plan-only or --single-gpu-sim.".into());
        }
        if !smoke && !plan_only && gpu0 == gpu1 {
            return Err("Dual-GPU mode requires distinct devices. Use --single-gpu-sim.".into());
        }
        let table_mib = table.unwrap_or(if smoke { 16 } else { FULL_RUN_TABLE_MIB });
        if table_mib == 0 || table_mib.checked_mul(1024 * 1024).is_none() {
            return Err("Invalid --table-mib size.".into());
        }
        let n = iters.unwrap_or(if smoke {
            200
        } else {
            FULL_RUN_PING_PONG_ITERS as usize
        });
        // Exact quarter-integer payload verification and no u32 wraparound.
        if !(1..=4_000_000).contains(&n) {
            return Err("--ping-pong-iters must be in 1..=4000000.".into());
        }
        Ok(Self {
            gpu0,
            gpu1: if smoke { gpu0 } else { gpu1 },
            table_mib,
            ping_pong_iters: n as u32,
            single_gpu_sim: smoke,
            plan_only,
        })
    }
}

fn main() -> ExitCode {
    // Step 0 drives both cards from this thread on purpose.
    rllm_cuda::context::allow_several_on_this_thread();
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    let result = BenchArgs::parse(args.into_iter())
        .map_err(Error::from)
        .and_then(|args| {
            if args.plan_only {
                println!("Offline simulation on the reference topology. No physical allocations.");
                simulate(&TopologyProfile::reference_blackwell_48_16_64())
            } else {
                run_cuda(&args)
            }
        });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Step 0 failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn simulate(topo: &TopologyProfile) -> Result<(), Error> {
    for cfg in [
        Qwen4ModelConfig::phase1_fp8_trunk_int4_engram(),
        Qwen4ModelConfig::phase1_full_fp8_zipf_engram(),
        Qwen4ModelConfig::phase3_asymmetric_moe_1m_context(),
    ] {
        let mut alloc =
            PagedPoolAllocator::new(MockPoolBackend::new(), topo, PageSize::Large16MiB)?;
        match PlacementPlanner::plan_qwen4(&mut alloc, &cfg) {
            Ok(plan) => println!("{plan}"),
            Err(err) => {
                println!("Skipped {} on this topology ({err})", cfg.profile_name);
                if let Some((peer_experts, plan)) = smallest_peer_split_that_fits(topo, &cfg)? {
                    println!(
                        "It fits with {peer_experts} instead of {} routed experts per layer on the peer:",
                        cfg.peer_experts
                    );
                    println!("{plan}");
                }
            }
        }
    }
    Ok(())
}

/// For a profile that splits the expert bank and does not fit: the smallest number of
/// experts on the peer above the configured one that does, with its plan.
fn smallest_peer_split_that_fits(
    topo: &TopologyProfile,
    cfg: &Qwen4ModelConfig,
) -> Result<Option<(usize, String)>, Error> {
    if cfg.peer_experts == 0 {
        return Ok(None);
    }
    for peer_experts in cfg.peer_experts + 1..Qwen4ModelConfig::ROUTED_EXPERTS {
        let cfg = Qwen4ModelConfig {
            peer_experts,
            ..cfg.clone()
        };
        let mut alloc =
            PagedPoolAllocator::new(MockPoolBackend::new(), topo, PageSize::Large16MiB)?;
        if let Ok(plan) = PlacementPlanner::plan_qwen4(&mut alloc, &cfg) {
            return Ok(Some((peer_experts, plan.to_string())));
        }
    }
    Ok(None)
}

fn describe(info: &GpuDeviceInfo) {
    let gib = TopologyProfile::GIB as f64;
    println!(
        "CUDA{} {} | sm_{}{} | {} SMs | {:.2}/{:.2} GiB free | ~{:.0} GB/s",
        info.ordinal,
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        info.sm_count,
        info.free_vram_bytes as f64 / gib,
        info.total_vram_bytes as f64 / gib,
        info.estimated_bandwidth_gbps()
    );
}

fn is_reference_pair(a: &GpuDeviceInfo, b: &GpuDeviceInfo) -> bool {
    a.ordinal != b.ordinal
        && a.compute_capability == (12, 0)
        && b.compute_capability == (12, 0)
        && a.name.contains("RTX PRO 5000")
        && b.name.contains("5070 Ti")
        && a.total_vram_bytes >= 46 * TopologyProfile::GIB
        && b.total_vram_bytes >= 15 * TopologyProfile::GIB
}

/// Why this run cannot be judged against the Step 0 thresholds, if it cannot. They describe the
/// reference pair at the size of a full run with no other workload on either card. `a` and `b` hold
/// the memory figures probed at the start of the run.
fn verdict_blocker(args: &BenchArgs, a: &GpuDeviceInfo, b: &GpuDeviceInfo) -> Option<String> {
    if args.single_gpu_sim {
        return Some("single-GPU functional run".into());
    }
    if !is_reference_pair(a, b) {
        return Some("not the reference pair in primary, peer order".into());
    }
    if args.table_mib != FULL_RUN_TABLE_MIB || args.ping_pong_iters != FULL_RUN_PING_PONG_ITERS {
        return Some(format!(
            "not the full size of {FULL_RUN_TABLE_MIB} MiB and {FULL_RUN_PING_PONG_ITERS} round trips"
        ));
    }
    for info in [a, b] {
        let used = info.total_vram_bytes.saturating_sub(info.free_vram_bytes);
        if used > IDLE_USED_LIMIT_BYTES {
            return Some(format!(
                "CUDA{} has {:.2} GiB in use, so another workload shares it",
                info.ordinal,
                used as f64 / TopologyProfile::GIB as f64
            ));
        }
    }
    None
}

/// Build and platform conditions that no argument can change.
fn platform_blocker() -> Option<String> {
    if !cfg!(target_os = "linux") {
        Some("not Linux".into())
    } else if cfg!(debug_assertions) {
        Some("debug build".into())
    } else {
        let online = std::fs::read_to_string("/sys/devices/system/cpu/online").ok();
        cpu_blocker(
            gather::cpus_allowed(),
            online.as_deref().and_then(count_cpu_list),
        )
    }
}

/// The CPU baseline takes one worker per CPU the process may use. Under a quota, as in a
/// container started with a CPU limit, it is slower and every CPU to GPU ratio higher.
fn cpu_blocker(allowed: usize, online: Option<usize>) -> Option<String> {
    let online = online.filter(|&online| allowed < online)?;
    Some(format!(
        "the process may use {allowed} of {online} CPUs, which slows the CPU baseline"
    ))
}

/// Counts the CPUs in a kernel list such as `0-23` or `0-3,8-11`.
fn count_cpu_list(list: &str) -> Option<usize> {
    list.trim()
        .split(',')
        .map(|range| {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let first = first.parse::<usize>().ok()?;
            last.parse::<usize>()
                .ok()?
                .checked_sub(first)
                .map(|n| n + 1)
        })
        .sum()
}

fn run_cuda(args: &BenchArgs) -> Result<(), Error> {
    // SAFETY: only probe the CUDA driver that cudarc will load for this run.
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Err("CUDA driver unavailable. Use --plan-only for offline planning.".into());
    }
    let count = CudaContext::device_count()? as usize;
    if args.gpu0 >= count || args.gpu1 >= count {
        return Err(format!(
            "Found {count} CUDA device(s). Check ordinals or use --single-gpu-sim with one GPU."
        )
        .into());
    }
    let ctx0 = CudaContext::new(args.gpu0)?;
    let ctx1 = if args.single_gpu_sim {
        Arc::clone(&ctx0)
    } else {
        CudaContext::new(args.gpu1)?
    };
    let info0 = GpuDeviceInfo::probe(&ctx0, args.gpu0)?;
    let info1 = if args.single_gpu_sim {
        info0.clone()
    } else {
        GpuDeviceInfo::probe(&ctx1, args.gpu1)?
    };
    if args.single_gpu_sim {
        println!("SINGLE-GPU SMOKE TEST | two streams on one device | functional checks only");
    } else {
        println!("DUAL-GPU MEASUREMENTS | mapped host UVA transport");
    }
    describe(&info0);
    if !args.single_gpu_sim {
        describe(&info1);
    }
    for info in [&info0, &info1] {
        if !info.unified_addressing || !info.can_map_host_memory {
            return Err(format!(
                "CUDA{} requires both UVA and mapped host memory.",
                info.ordinal
            )
            .into());
        }
    }
    if !args.single_gpu_sim {
        let reach = PeerReachability::probe(args.gpu0, args.gpu1)?;
        println!(
            "P2P capability primary -> peer: {}, peer -> primary: {}. Tests use mapped host memory.",
            reach.primary_to_peer_p2p, reach.peer_to_primary_p2p
        );
        if info0.total_vram_bytes < info1.total_vram_bytes {
            println!("Primary has less VRAM than the peer. Check --gpu0 and --gpu1.");
        }
        println!("Placement simulation using available VRAM and an assumed 64 GiB host.");
        simulate(&build_live_topology(
            &info0,
            &info1,
            reach,
            64 * TopologyProfile::GIB,
        ))?;
    }
    if args.table_mib as u64 * TopologyProfile::MIB >= info1.free_vram_bytes {
        return Err("Table exceeds available VRAM. Reduce --table-mib.".into());
    }
    let (ptx0, ptx1) = compiler::compile_for(info0.compute_capability, info1.compute_capability)?;
    let mod0 = ctx0.load_module(ptx0)?;
    let mod1 = if args.single_gpu_sim {
        Arc::clone(&mod0)
    } else {
        ctx1.load_module(ptx1)?
    };
    let n = args.ping_pong_iters;
    let bounce_us = ping_pong::host_bounce(&ctx0, &ctx1, &mod1, n)?;
    let uva_us = ping_pong::uva(&ctx0, &ctx1, &mod0, &mod1, n)?;
    println!("8 KiB round trip | {n} iterations | all 2048 floats verified per final payload");
    if !args.single_gpu_sim {
        println!(
            "Mean bounce {bounce_us:.2} us | UVA {uva_us:.2} us | {:.2}x",
            bounce_us / uva_us
        );
    }

    println!(
        "INT4 gather | {} MiB table | CPU baseline on {} threads",
        args.table_mib,
        gather::cpu_threads()
    );
    let results = gather::bench_engram_gather_offload(
        &ctx0,
        &ctx1,
        &mod0,
        &mod1,
        args.table_mib,
        args.single_gpu_sim,
    )?;
    let blocker = platform_blocker().or_else(|| verdict_blocker(args, &info0, &info1));
    if !args.single_gpu_sim {
        for r in &results {
            println!(
                "{} rows | median CPU {:.3} ms | peer BF16 {:.3} ms ({:.2}x) | packed INT4 {:.3} ms ({:.2}x)",
                r.rows,
                r.cpu_ms,
                r.gpu1_ms,
                r.cpu_ms / r.gpu1_ms,
                r.packed_ms,
                r.cpu_ms / r.packed_ms
            );
        }
    } else {
        for r in &results {
            println!(
                "{} rows | CPU + HtoD, BF16 transfer and packed INT4 transfer verified",
                r.rows
            );
        }
        println!("Smoke test passed. Reference hardware gates skipped.");
        return Ok(());
    }
    if let Some(reason) = &blocker {
        println!("Thresholds not applied: {reason}.");
    }
    println!(
        "{}",
        decision::evaluate_decision(blocker.is_none(), bounce_us, uva_us, &results).summary()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(flags: &str) -> Result<BenchArgs, String> {
        BenchArgs::parse(flags.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn smoke_uses_one_device_and_small_defaults() {
        let args = parse("--gpu0 2 --single-gpu-sim").unwrap();
        assert_eq!((args.gpu0, args.gpu1), (2, 2));
        assert_eq!(args.table_mib, 16);
        assert_eq!(
            parse("--table-mib 8 --single-gpu-sim").unwrap().table_mib,
            8
        );
        assert_eq!(parse("").unwrap().table_mib, 1024);
    }

    #[test]
    fn reference_pair_requires_the_target_devices_and_order() {
        let device = |ordinal, name: &str, gib| GpuDeviceInfo {
            ordinal,
            name: name.into(),
            compute_capability: (12, 0),
            sm_count: 1,
            free_vram_bytes: 0,
            total_vram_bytes: gib * TopologyProfile::GIB,
            mem_bus_width_bits: 0,
            mem_clock_khz: 0,
            unified_addressing: true,
            can_map_host_memory: true,
        };
        let primary = device(0, "NVIDIA RTX PRO 5000 Blackwell", 48u64);
        let mut peer = device(1, "NVIDIA GeForce RTX 5070 Ti", 16u64);
        assert!(is_reference_pair(&primary, &peer));
        assert!(!is_reference_pair(&peer, &primary));
        assert!(!is_reference_pair(
            &primary,
            &device(1, "RTX 4060 Ti", 16u64)
        ));
        assert!(!is_reference_pair(
            &primary,
            &device(1, "RTX 5070 Ti", 8u64)
        ));
        peer.ordinal = 0;
        assert!(!is_reference_pair(&primary, &peer));
    }

    #[test]
    fn thresholds_apply_only_to_an_idle_reference_pair_at_the_full_size() {
        let gib = TopologyProfile::GIB;
        let device = |ordinal, name: &str, total: u64, used: u64| GpuDeviceInfo {
            ordinal,
            name: name.into(),
            compute_capability: (12, 0),
            sm_count: 1,
            free_vram_bytes: total - used,
            total_vram_bytes: total,
            mem_bus_width_bits: 0,
            mem_clock_khz: 0,
            unified_addressing: true,
            can_map_host_memory: true,
        };
        // What the reference node reports, with this process's own contexts loaded.
        let primary = device(0, "NVIDIA RTX PRO 5000 Blackwell", 50_754_289_664, gib / 3);
        let peer = device(1, "NVIDIA GeForce RTX 5070 Ti", 16_611_278_848, gib / 3);
        let blocker = |flags: &str, a: &GpuDeviceInfo, b: &GpuDeviceInfo| {
            verdict_blocker(&parse(flags).unwrap(), a, b)
        };
        assert_eq!(blocker("", &primary, &peer), None);
        assert_eq!(
            blocker("--table-mib 1024 --ping-pong-iters 2000", &primary, &peer),
            None
        );
        for flags in [
            "--table-mib 16",
            "--table-mib 2048",
            "--ping-pong-iters 200",
            "--ping-pong-iters 4000",
        ] {
            let reason = blocker(flags, &primary, &peer).expect(flags);
            assert!(reason.contains("full size"), "{flags}: {reason}");
        }
        assert!(blocker("", &peer, &primary).unwrap().contains("pair"));
        assert!(blocker("--single-gpu-sim", &primary, &primary).is_some());

        // A text-to-speech service held 9 GiB of the peer when this rule was written.
        let shared = device(1, "NVIDIA GeForce RTX 5070 Ti", 16_611_278_848, 9 * gib);
        let reason = blocker("", &primary, &shared).unwrap();
        assert!(
            reason.contains("CUDA1") && reason.contains("9.00 GiB"),
            "{reason}"
        );
        let busy = device(0, "NVIDIA RTX PRO 5000 Blackwell", 50_754_289_664, gib + 1);
        assert!(blocker("", &busy, &peer).unwrap().contains("CUDA0"));
        let limit = device(0, "NVIDIA RTX PRO 5000 Blackwell", 50_754_289_664, gib);
        assert_eq!(blocker("", &limit, &peer), None);
    }

    #[test]
    fn a_cpu_quota_blocks_the_verdict() {
        assert_eq!(count_cpu_list("0-23\n"), Some(24));
        assert_eq!(count_cpu_list("0-3,8-11,15"), Some(9));
        assert_eq!(count_cpu_list("0"), Some(1));
        for bad in ["", "x", "3-1", "0-"] {
            assert_eq!(count_cpu_list(bad), None, "{bad:?}");
        }
        // The scripts of `tools/target` cap their container at 8 of the node's 24 CPUs.
        let reason = cpu_blocker(8, Some(24)).unwrap();
        assert!(reason.contains("8 of 24 CPUs"), "{reason}");
        assert_eq!(cpu_blocker(24, Some(24)), None);
        assert_eq!(cpu_blocker(24, None), None);
    }

    #[test]
    fn rejects_invalid_modes_and_sizes() {
        for flags in [
            "--gpu1 0",
            "--table-mib 0",
            "--table-mib 18446744073709551615",
            "--single-gpu-sim --plan-only",
            "--ping-pong-iters 0",
            "--ping-pong-iters 4294967295",
            "--gpu0",
            "--gpu1 -1",
            "--bad",
        ] {
            assert!(parse(flags).is_err(), "{flags}");
        }
    }
}
