//! The mapped ring between two cards, beyond what one benchmark run covers: many runs on
//! fresh rings, and a kernel whose partner never answers.
//!
//! Test-only. Cards are chosen as in `page_checks`.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaModule, LaunchConfig, PushKernelArg};
use rllm_cuda::{GpuDeviceInfo, ZeroCopyRingChannel};

use crate::compiler::compile_for;
use crate::page_checks::{Pair, TestResult};
use crate::ping_pong;

const FLOATS: usize = 2048;
const BYTES: usize = FLOATS * size_of::<f32>();
const ONE_BLOCK: LaunchConfig = LaunchConfig {
    grid_dim: (1, 1, 1),
    block_dim: (256, 1, 1),
    shared_mem_bytes: 0,
};
/// Polling cycles before a ring kernel gives up: a fraction of a second on these cards.
const SHORT_TIMEOUT: u64 = 50_000_000;

fn modules(pair: &Pair) -> TestResult<(Arc<CudaModule>, Arc<CudaModule>)> {
    let capability = |ctx: &Arc<CudaContext>| -> TestResult<(i32, i32)> {
        Ok(GpuDeviceInfo::probe(ctx, ctx.ordinal())?.compute_capability)
    };
    let (ptx0, ptx1) = compile_for(capability(&pair.primary)?, capability(&pair.peer)?)?;
    let mod0 = pair.primary.load_module(ptx0)?;
    let mod1 = if pair.same_device() {
        Arc::clone(&mod0)
    } else {
        pair.peer.load_module(ptx1)?
    };
    Ok((mod0, mod1))
}

/// Every call allocates, maps and frees its own ring, and verifies all 2,048 floats of the
/// final payload. The persistent kernels of both cards poll that ring at the same time.
#[test]
#[ignore = "requires two CUDA GPUs and NVRTC: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_ping_pong_repeats_on_fresh_rings() -> TestResult {
    let pair = Pair::open()?;
    let (mod0, mod1) = modules(&pair)?;
    // One device does not promise to run both persistent kernels at once. Stay short there.
    let counts: &[u32] = if pair.same_device() {
        &[1, 2, 25, 200]
    } else {
        &[1, 2, 3, 25, 200, 2000, 20_000]
    };
    for round in 1..=3 {
        for &n in counts {
            let uva = ping_pong::uva(&pair.primary, &pair.peer, &mod0, &mod1, n)?;
            print!("round {round}: {n} round trips verified | UVA {uva:.2} us");
            if n <= 2000 {
                let bounce = ping_pong::host_bounce(&pair.primary, &pair.peer, &mod1, n)?;
                print!(" | bounce {bounce:.2} us");
            }
            println!();
        }
    }
    pair.check_err()
}

/// A ring kernel that never hears from its partner must stop by itself, say so in the
/// status word, and leave both contexts fit for the next run.
#[test]
#[ignore = "requires two CUDA GPUs and NVRTC: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_lone_ring_kernel_times_out_and_the_cards_recover() -> TestResult {
    let pair = Pair::open()?;
    let (mod0, mod1) = modules(&pair)?;
    let mut ring = ZeroCopyRingChannel::new(&pair.primary, &pair.peer, BYTES, BYTES)?;
    let off = ring.offsets;
    let offsets = [
        off.seq_offset,
        off.ack_offset,
        off.master_status_offset,
        off.worker_status_offset,
        off.req_payload_offset,
        off.resp_payload_offset,
    ]
    .map(|v| v as u32);
    let (base0, base1) = (ring.gpu0_base_ptr, ring.gpu1_base_ptr);
    let rounds = 5u32;

    // The master alone publishes request 1 and never sees it acknowledged.
    pair.primary.bind_to_thread()?;
    let master = mod0.load_function("uva_ping_master_8kb")?;
    let s0 = pair.primary.new_stream()?;
    let mut output = s0.alloc_zeros::<f32>(FLOATS)?;
    {
        let mut launch = s0.launch_builder(&master);
        launch.arg(&base0);
        for offset in &offsets {
            launch.arg(offset);
        }
        launch.arg(&mut output).arg(&rounds).arg(&SHORT_TIMEOUT);
        // SAFETY: the argument list of `uva_ping_master_8kb`. The ring and `output` hold
        // FLOATS floats each and outlive the synchronize below.
        unsafe { launch.launch(ONE_BLOCK)? };
    }
    s0.synchronize()?;
    assert_eq!(ring.master_watchdog_status(), 1, "master status");
    assert_eq!(ring.worker_watchdog_status(), 0, "worker status");
    assert_eq!(ring.buffer.read_u32_volatile(off.seq_offset), 1);
    assert_eq!(ring.buffer.read_u32_volatile(off.ack_offset), 0);
    let untouched = s0.clone_dtoh(&output)?;
    s0.synchronize()?;
    assert!(untouched.iter().all(|&v| v == 0.0), "master wrote a result");

    // The worker alone never sees request 1.
    ring.reset();
    pair.peer.bind_to_thread()?;
    let worker = mod1.load_function("uva_pong_worker_8kb")?;
    let s1 = pair.peer.new_stream()?;
    {
        let mut launch = s1.launch_builder(&worker);
        launch.arg(&base1);
        for offset in &offsets {
            launch.arg(offset);
        }
        launch.arg(&rounds).arg(&SHORT_TIMEOUT);
        // SAFETY: the argument list of `uva_pong_worker_8kb`, on the same ring.
        unsafe { launch.launch(ONE_BLOCK)? };
    }
    s1.synchronize()?;
    assert_eq!(ring.master_watchdog_status(), 0, "master status");
    assert_eq!(ring.worker_watchdog_status(), 2, "worker status");
    assert_eq!(ring.buffer.read_u32_volatile(off.seq_offset), 0);
    assert_eq!(ring.buffer.read_u32_volatile(off.ack_offset), 0);

    // Pre-set worker fault causes master to exit early without overwriting worker's fault.
    ring.reset();
    // SAFETY: exclusive host access while no kernel is running on the ring.
    unsafe {
        ring.buffer
            .host_ptr()
            .add(off.worker_status_offset)
            .cast::<u32>()
            .write_volatile(2);
    }
    pair.primary.bind_to_thread()?;
    {
        let mut launch = s0.launch_builder(&master);
        launch.arg(&base0);
        for offset in &offsets {
            launch.arg(offset);
        }
        launch.arg(&mut output).arg(&rounds).arg(&SHORT_TIMEOUT);
        // SAFETY: as above.
        unsafe { launch.launch(ONE_BLOCK)? };
    }
    s0.synchronize()?;
    assert_eq!(ring.master_watchdog_status(), 0);
    assert_eq!(ring.worker_watchdog_status(), 2);

    drop(ring);
    pair.check_err()?;

    // Both cards still complete a normal exchange.
    let uva = ping_pong::uva(&pair.primary, &pair.peer, &mod0, &mod1, 200)?;
    println!("both timeouts reported, then 200 round trips verified | UVA {uva:.2} us");
    pair.check_err()
}
