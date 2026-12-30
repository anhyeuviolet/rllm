//! Two 8 KiB round-trip paths with identical input, warmup and full output checks.
use std::{sync::Arc, thread, time::Instant};

use cudarc::driver::{CudaContext, CudaModule, DriverError, LaunchConfig, PushKernelArg};
use rllm_cuda::{MappedPinnedBuffer, ZeroCopyRingChannel};

const FLOATS: usize = 2048;
const BYTES: usize = FLOATS * size_of::<f32>();
const WARMUP: u32 = 25;
const CFG: LaunchConfig = LaunchConfig {
    grid_dim: (1, 1, 1),
    block_dim: (256, 1, 1),
    shared_mem_bytes: 0,
};
type Error = Box<dyn std::error::Error>;

fn initial(i: usize) -> f32 {
    i as f32 * 0.25
}

fn verify(data: &[f32], iters: u32) -> Result<(), Error> {
    if data.len() != FLOATS {
        return Err(format!("Expected {FLOATS} floats, got {}", data.len()).into());
    }
    for (i, &actual) in data.iter().enumerate() {
        // Quarter-integers remain exact for the bounded number of iterations.
        let expected = initial(i) + iters as f32;
        if actual != expected {
            return Err(
                format!("Payload mismatch at [{i}]: got {actual}, expected {expected}").into(),
            );
        }
    }
    Ok(())
}

pub fn host_bounce(
    ctx0: &Arc<CudaContext>,
    ctx1: &Arc<CudaContext>,
    mod1: &Arc<CudaModule>,
    iters: u32,
) -> Result<f64, Error> {
    let request = MappedPinnedBuffer::alloc_zeroed(ctx0, BYTES)?;
    let response = MappedPinnedBuffer::alloc_zeroed(ctx0, BYTES)?;
    // SAFETY: distinct, aligned, zeroed allocations outlive the streams. Each
    // producer is synchronized before the other device consumes its data.
    let req = unsafe { std::slice::from_raw_parts_mut(request.host_ptr().cast::<f32>(), FLOATS) };
    let resp = unsafe { std::slice::from_raw_parts_mut(response.host_ptr().cast::<f32>(), FLOATS) };
    let s0 = ctx0.new_stream()?;
    let s1 = ctx1.new_stream()?;
    let init: Vec<_> = (0..FLOATS).map(initial).collect();
    let mut a = s0.clone_htod(&init)?;
    let mut b = s1.alloc_zeros::<f32>(FLOATS)?;
    let mut out = s1.alloc_zeros::<f32>(FLOATS)?;
    let add = mod1.load_function("bounce_add_one_8kb")?;
    let count = FLOATS as u32;
    s0.synchronize()?;
    s1.synchronize()?;

    let mut run = |steps: u32| -> Result<(), DriverError> {
        for _ in 0..steps {
            s0.memcpy_dtoh(&a, req)?;
            s0.synchronize()?;
            s1.memcpy_htod(req, &mut b)?;
            // SAFETY: both buffers contain count floats, the kernel uses one block.
            unsafe {
                s1.launch_builder(&add)
                    .arg(&b)
                    .arg(&mut out)
                    .arg(&count)
                    .launch(CFG)?;
            }
            s1.memcpy_dtoh(&out, resp)?;
            s1.synchronize()?;
            s0.memcpy_htod(resp, &mut a)?;
            s0.synchronize()?;
        }
        Ok(())
    };
    run(WARMUP)?;
    let start = Instant::now();
    run(iters)?;
    let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
    let actual = s0.clone_dtoh(&a)?;
    s0.synchronize()?;
    verify(&actual, WARMUP + iters)?;
    Ok(us)
}

pub fn uva(
    ctx0: &Arc<CudaContext>,
    ctx1: &Arc<CudaContext>,
    mod0: &Arc<CudaModule>,
    mod1: &Arc<CudaModule>,
    iters: u32,
) -> Result<f64, Error> {
    let mut ring = ZeroCopyRingChannel::new(ctx0, ctx1, BYTES, BYTES)?;
    ctx0.bind_to_thread()?;
    let master = mod0.load_function("uva_ping_master_8kb")?;
    ctx1.bind_to_thread()?;
    let worker = mod1.load_function("uva_pong_worker_8kb")?;
    let s0 = ctx0.new_stream()?;
    let s1 = ctx1.new_stream()?;
    let mut output = s0.alloc_zeros::<f32>(FLOATS)?;
    s0.synchronize()?;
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
    let base0 = ring.gpu0_base_ptr;
    let base1 = ring.gpu1_base_ptr;
    // Keep a stalled smoke test short on a Windows display GPU. A single GPU
    // is not guaranteed to schedule both persistent blocks concurrently.
    let timeout: u64 = if cfg!(windows) || ctx0.ordinal() == ctx1.ordinal() {
        150_000_000
    } else {
        10_000_000_000
    };

    let mut run = |n: u32| -> Result<f64, Error> {
        ring.reset();
        let elapsed = thread::scope(|scope| -> Result<_, Error> {
            let w = scope.spawn(|| -> Result<(), DriverError> {
                ctx1.bind_to_thread()?;
                let mut launch = s1.launch_builder(&worker);
                launch.arg(&base1);
                for offset in &offsets {
                    launch.arg(offset);
                }
                launch.arg(&n).arg(&timeout);
                // SAFETY: the worker owns the response and ack. Its stream
                // finishes before we read or reset the mapped ring.
                unsafe {
                    launch.launch(CFG)?;
                }
                s1.synchronize()
            });
            ctx0.bind_to_thread()?;
            let mut launch = s0.launch_builder(&master);
            launch.arg(&base0);
            for offset in &offsets {
                launch.arg(offset);
            }
            launch.arg(&mut output).arg(&n).arg(&timeout);
            let start = Instant::now();
            // SAFETY: the master owns the request and seq. Its output and both
            // payloads hold exactly FLOATS floats for a 256-thread block.
            unsafe {
                launch.launch(CFG)?;
            }
            s0.synchronize()?;
            let elapsed = start.elapsed();
            w.join().map_err(|_| "UVA worker thread panicked")??;
            Ok(elapsed)
        })?;
        let status = ring.watchdog_status();
        if !status.is_ok() {
            return Err(format!(
                "UVA watchdog (master={}, worker={}) after launching {n} iterations. Check concurrent kernel scheduling and mapped host memory.",
                status.master, status.worker
            )
            .into());
        }
        let actual = s0.clone_dtoh(&output)?;
        s0.synchronize()?;
        verify(&actual, n)?;
        Ok(elapsed.as_secs_f64() * 1e6 / f64::from(n))
    };
    run(WARMUP)?;
    // A watchdog inside the poll loop does not cap the total duration of
    // a successful persistent kernel. Bound launch lengths on display GPUs.
    let batch = if cfg!(windows) { 2000 } else { iters };
    let mut remaining = iters;
    let mut total_us = 0.;
    while remaining != 0 {
        let steps = remaining.min(batch);
        total_us += run(steps)? * f64::from(steps);
        remaining -= steps;
    }
    Ok(total_us / f64::from(iters))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_corruption_anywhere_and_nonfinite_data() {
        let mut payload: Vec<_> = (0..FLOATS).map(|i| initial(i) + 500.).collect();
        verify(&payload, 500).unwrap();
        assert!(verify(&payload[..FLOATS - 1], 500).is_err());
        for bad in [0., f32::NAN, f32::INFINITY] {
            payload[FLOATS - 1] = bad;
            assert!(verify(&payload, 500).is_err());
        }
    }
}
