//! Compare three paths delivering the same BF16 vectors to GPU 0. This measures
//! a contiguous synthetic table, independently of the placement simulation.

use std::error::Error;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtrMut, LaunchConfig,
    PushKernelArg, result as cuda_result,
};
use rllm_cuda::{MappedPinnedBuffer, ZeroCopyRingChannel};

const HIDDEN_DIM: usize = 2560;
const GROUP: usize = 128;
const PACKED_BYTES: usize = HIDDEN_DIM / 2;
const WIRE_BYTES: usize = PACKED_BYTES + HIDDEN_DIM / GROUP * size_of::<f32>();
const ROW_STRIDE: usize = WIRE_BYTES.next_multiple_of(128);
pub(super) const TARGET_ROWS: usize = 32_768;

type BenchResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug)]
pub(super) struct GatherResult {
    pub(super) rows: usize,
    pub(super) cpu_ms: f64,
    pub(super) gpu1_ms: f64,
    pub(super) packed_ms: f64,
}

fn table_rows(table_mib: usize) -> BenchResult<u32> {
    let rows = table_mib
        .checked_mul(1024 * 1024)
        .ok_or("table size overflow")?
        / ROW_STRIDE;
    if !(1..=i32::MAX as usize).contains(&rows) {
        return Err("table must contain 1..=2^31-1 rows for the CUDA initialization grid".into());
    }
    Ok(rows as u32)
}

fn row_grid(rows: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

// SplitMix64 with a fixed seed. Each path replays the same trace, with a
// separate warmup and fresh scattered indices for every measured iteration.
fn requests(table_rows: u32, rows: usize, trials: usize) -> Vec<Vec<u32>> {
    let mut state = rows as u64;
    let mut index = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut h = state;
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((h ^ (h >> 31)) % u64::from(table_rows)) as u32
    };
    (0..=trials)
        .map(|_| (0..rows).map(|_| index()).collect())
        .collect()
}

#[inline]
fn bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn cpu_gather(table: &[u8], indices: &[u32], out: &mut [u16]) {
    assert_eq!(out.len(), indices.len() * HIDDEN_DIM);
    for (&index, dst) in indices.iter().zip(out.as_chunks_mut::<HIDDEN_DIM>().0) {
        let start = index as usize * ROW_STRIDE;
        let (packed, scales) = table[start..start + WIRE_BYTES].split_at(PACKED_BYTES);
        let (groups, _) = packed.as_chunks::<{ GROUP / 2 }>();
        for ((bytes, &scale), group) in groups
            .iter()
            .zip(scales.as_chunks::<4>().0)
            .zip(dst.as_chunks_mut::<GROUP>().0)
        {
            let scale = f32::from_le_bytes(scale);
            for (&v, pair) in bytes.iter().zip(group.as_chunks_mut::<2>().0) {
                pair[0] = bf16_rne((f32::from(v & 15) - 8.0) * scale);
                pair[1] = bf16_rne((f32::from(v >> 4) - 8.0) * scale);
            }
        }
    }
}

fn verify(path: &str, reference: &[u16], actual: &[u16]) -> BenchResult<()> {
    if reference.len() != actual.len() {
        return Err(format!("{path}: output length mismatch").into());
    }
    for (i, (&expected, &got)) in reference.iter().zip(actual).enumerate() {
        // All synthetic values are finite. Reject NaN sentinels on either side.
        if expected & 0x7f80 == 0x7f80 || expected != got {
            return Err(format!(
                "{path}: BF16 mismatch at row {}, column {}: expected {expected:#06x}, got {got:#06x}",
                i / HIDDEN_DIM, i % HIDDEN_DIM
            ).into());
        }
    }
    Ok(())
}

/// CPUs the process may use. A CPU quota or an affinity mask makes this fewer than the
/// machine has.
pub(super) fn cpus_allowed() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

/// Worker threads of the CPU baseline. A CPU quota on the process lowers this and with
/// it the baseline, which flatters the GPU paths.
pub(super) fn cpu_threads() -> usize {
    cpus_allowed().min(32)
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    (samples[(samples.len() - 1) / 2] + samples[samples.len() / 2]) / 2.0
}

fn poison_dst(stream: &Arc<CudaStream>, dst: &mut CudaSlice<u16>) -> BenchResult<()> {
    stream.context().bind_to_thread()?;
    let bytes = dst.len() * size_of::<u16>();
    let (ptr, guard) = dst.device_ptr_mut(stream);
    // SAFETY: dst belongs to stream and all bits set is a valid u16 (a BF16 NaN).
    unsafe { cuda_result::memset_d8_async(ptr, 0xff, bytes, stream.cu_stream())? };
    drop(guard);
    stream.synchronize()?;
    Ok(())
}

struct Path {
    name: &'static str,
    gather: CudaFunction,
    consume: CudaFunction,
}

struct Gather {
    s0: Arc<CudaStream>,
    s1: Arc<CudaStream>,
    table: CudaSlice<u8>,
    table_rows: u32,
    bf16: Path,
    packed: Path,
}

impl Gather {
    fn gpu_trial(
        &self,
        path: &Path,
        ring: &mut ZeroCopyRingChannel,
        indices: &[u32],
        dst: &mut CudaSlice<u16>,
    ) -> BenchResult<f64> {
        let cfg = row_grid(u32::try_from(indices.len())?);
        let req = ring.offsets.req_payload_offset;
        let resp = ring.offsets.resp_payload_offset;
        let index_ptr = ring.gpu1_base_ptr + req as u64;
        let response_ptr = ring.gpu1_base_ptr + resp as u64;
        let input_ptr = ring.gpu0_base_ptr + resp as u64;
        // SAFETY: request and response are disjoint aligned regions sized for
        // this batch. Both streams were synchronized before reusing the ring.
        unsafe {
            let base = ring.buffer.host_ptr();
            base.add(req)
                .cast::<u32>()
                .copy_from_nonoverlapping(indices.as_ptr(), indices.len());
            base.add(resp)
                .write_bytes(0xff, ring.offsets.resp_payload_bytes);
        }
        poison_dst(&self.s0, dst)?;
        let t = Instant::now();
        self.s1.context().bind_to_thread()?;
        let mut gather = self.s1.launch_builder(&path.gather);
        gather
            .arg(&self.table)
            .arg(&index_ptr)
            .arg(&response_ptr)
            .arg(&self.table_rows);
        // SAFETY: each block reads one bounded table row, writing either
        // 1,360 packed bytes or 5,120 BF16 bytes. The ring fits both.
        unsafe { gather.launch(cfg)? };
        self.s1.synchronize()?;
        self.s0.context().bind_to_thread()?;
        let mut consume = self.s0.launch_builder(&path.consume);
        consume.arg(&input_ptr).arg(dst);
        // SAFETY: the matching consumer writes HIDDEN_DIM u16s per block.
        unsafe { consume.launch(cfg)? };
        self.s0.synchronize()?;
        Ok(t.elapsed().as_secs_f64() * 1000.0)
    }

    fn measure(&self, table: &[u8], rows: usize, trials: usize) -> BenchResult<GatherResult> {
        let inputs = requests(self.table_rows, rows, trials);
        let elems = rows * HIDDEN_DIM;
        let out_bytes = elems * size_of::<u16>();
        let mut ring = ZeroCopyRingChannel::new(
            self.s0.context(),
            self.s1.context(),
            rows * size_of::<u32>(),
            out_bytes,
        )?;
        let mut dst = self.s0.alloc_zeros::<u16>(elems)?;
        let mut readback = vec![0xffff; elems];
        let mut check =
            |name: &str, reference: &[u16], output: &CudaSlice<u16>| -> BenchResult<()> {
                readback.fill(0xffff);
                self.s0.memcpy_dtoh(output, &mut readback)?;
                self.s0.synchronize()?;
                verify(name, reference, &readback)
            };
        // Keep the CPU reference independent of both GPU response buffers.
        let staging = MappedPinnedBuffer::alloc_zeroed(self.s0.context(), out_bytes)?;
        let chunk = rows.div_ceil(cpu_threads());
        let mut cpu = Vec::with_capacity(trials);
        let mut bf16 = Vec::with_capacity(trials);
        let mut packed = Vec::with_capacity(trials);

        thread::scope(|scope| -> BenchResult<()> {
            // Workers are created once per batch size. Request and completion
            // channels delimit exclusive writes to disjoint pinned slices.
            let mut workers = Vec::new();
            for start in (0..rows).step_by(chunk) {
                let end = (start + chunk).min(rows);
                let (job, jobs) = mpsc::channel::<usize>();
                let (done, completion) = mpsc::channel();
                let (staging, inputs) = (&staging, &inputs);
                scope.spawn(move || {
                    while let Ok(i) = jobs.recv() {
                        // SAFETY: no host or device reads while a job runs.
                        // Each worker writes only [start, end) for this batch.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                staging.host_ptr().cast::<u16>().add(start * HIDDEN_DIM),
                                (end - start) * HIDDEN_DIM,
                            )
                        };
                        cpu_gather(table, &inputs[i][start..end], out);
                        if done.send(()).is_err() {
                            break;
                        }
                    }
                });
                workers.push((job, completion));
            }

            // Replay the complete trace per GPU path. Avoid running the second
            // GPU gather immediately after the first with identical indices.
            for (path, times, time_cpu) in [
                (&self.bf16, &mut bf16, true),
                (&self.packed, &mut packed, false),
            ] {
                for (i, input) in inputs.iter().enumerate() {
                    if time_cpu {
                        poison_dst(&self.s0, &mut dst)?;
                    }
                    // SAFETY: all previous jobs and HtoD operations completed.
                    unsafe { staging.host_ptr().write_bytes(0xff, out_bytes) };
                    let t = Instant::now();
                    for (job, _) in &workers {
                        job.send(i)?;
                    }
                    for (_, completion) in &workers {
                        completion.recv()?;
                    }
                    // SAFETY: workers cannot write again until the next job.
                    let reference = unsafe {
                        std::slice::from_raw_parts(staging.host_ptr().cast::<u16>(), elems)
                    };
                    if time_cpu {
                        self.s0.memcpy_htod(reference, &mut dst)?;
                        self.s0.synchronize()?;
                        let elapsed = t.elapsed().as_secs_f64() * 1000.0;
                        check("CPU + HtoD", reference, &dst)?;
                        if i > 0 {
                            cpu.push(elapsed);
                        }
                    }
                    let elapsed = self.gpu_trial(path, &mut ring, input, &mut dst)?;
                    check(path.name, reference, &dst)?;
                    if i > 0 {
                        times.push(elapsed);
                    }
                }
            }
            Ok(())
        })?;

        Ok(GatherResult {
            rows,
            cpu_ms: median_ms(&mut cpu),
            gpu1_ms: median_ms(&mut bf16),
            packed_ms: median_ms(&mut packed),
        })
    }
}

pub(super) fn bench_engram_gather_offload(
    ctx0: &Arc<CudaContext>,
    ctx1: &Arc<CudaContext>,
    mod0: &Arc<CudaModule>,
    mod1: &Arc<CudaModule>,
    table_mib: usize,
    smoke: bool,
) -> BenchResult<Vec<GatherResult>> {
    let rows = table_rows(table_mib)?;
    ctx1.bind_to_thread()?;
    let s1 = ctx1.new_stream()?;
    let init = mod1.load_function("init_engram_table_gddr7")?;
    let gather_bf16 = mod1.load_function("engram_int4_gather_dequant_bf16")?;
    let gather_int4 = mod1.load_function("engram_gather_packed_int4")?;
    // SAFETY: one block initializes every byte of each row, including padding.
    let mut table = unsafe { s1.alloc::<u8>(rows as usize * ROW_STRIDE)? };
    let rows64 = u64::from(rows);
    let mut init_launch = s1.launch_builder(&init);
    init_launch.arg(&mut table).arg(&rows64);
    unsafe { init_launch.launch(row_grid(rows))? };
    s1.synchronize()?;
    let host_table = s1.clone_dtoh(&table)?;
    s1.synchronize()?;

    ctx0.bind_to_thread()?;
    let gather = Gather {
        s0: ctx0.new_stream()?,
        s1,
        table,
        table_rows: rows,
        bf16: Path {
            name: "GPU1 BF16",
            gather: gather_bf16,
            consume: mod0.load_function("gpu0_consume_uva_bf16")?,
        },
        packed: Path {
            name: "GPU1 INT4 + GPU0 dequant",
            gather: gather_int4,
            consume: mod0.load_function("gpu0_dequant_uva_int4")?,
        },
    };
    let (batches, trials) = if smoke {
        ([128, 1024], 2)
    } else {
        ([8192, TARGET_ROWS], 5)
    };
    batches
        .into_iter()
        .map(|n| gather.measure(&host_table, n, trials))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_sizing_rejects_overflow_and_omits_incomplete_rows() {
        assert!(table_rows(0).is_err());
        assert!(table_rows(usize::MAX).is_err());
        assert_eq!(table_rows(1).unwrap(), 744);
        assert_eq!((WIRE_BYTES, ROW_STRIDE), (1360, 1408));
    }

    #[test]
    fn equal_traces_across_paths_but_new_indices_each_iteration() {
        let inputs = requests(257, 128, 5);
        assert_eq!(inputs, requests(257, 128, 5));
        assert_eq!(inputs.len(), 6);
        assert!(inputs.windows(2).all(|p| p[0] != p[1]));
        assert!(inputs.iter().flatten().all(|&i| i < 257));
    }

    #[test]
    fn cpu_reference_decodes_nibbles_scales_and_row_order() {
        let mut table = vec![0xff; 2 * ROW_STRIDE];
        for (i, row) in table.as_chunks_mut::<ROW_STRIDE>().0.iter_mut().enumerate() {
            row[..PACKED_BYTES].fill(if i == 0 { 0xf0 } else { 0x97 });
            for (group, scale) in row[PACKED_BYTES..WIRE_BYTES]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                scale.copy_from_slice(&(0.5 * (group + 1) as f32).to_le_bytes());
            }
        }
        let mut dst = vec![0xffff; 3 * HIDDEN_DIM];
        cpu_gather(&table, &[1, 0, 1], &mut dst);
        assert_eq!(&dst[..2], &[0xbf00, 0x3f00]); // -0.5, +0.5
        assert_eq!(&dst[126..130], &[0xbf00, 0x3f00, 0xbf80, 0x3f80]);
        assert_eq!(&dst[HIDDEN_DIM..HIDDEN_DIM + 2], &[0xc080, 0x4060]); // -4, +3.5
        assert_eq!(&dst[HIDDEN_DIM - 2..HIDDEN_DIM], &[0xc120, 0x4120]); // -10, +10
        assert_eq!(&dst[..HIDDEN_DIM], &dst[2 * HIDDEN_DIM..]);
    }

    #[test]
    fn rounding_halfway_is_ties_to_even() {
        assert_eq!(bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
    }

    #[test]
    fn verification_detects_stale_tail_and_unwritten_sentinels() {
        let expected = vec![0x3f80; HIDDEN_DIM * 2];
        let mut actual = expected.clone();
        verify("test", &expected, &actual).unwrap();
        *actual.last_mut().unwrap() = 0xffff;
        let err = verify("test", &expected, &actual).unwrap_err().to_string();
        assert!(err.contains("row 1, column 2559"));
        assert!(verify("test", &actual, &actual).is_err());
        assert!(verify("test", &[0x7f80], &[0x7f80]).is_err());
        assert!(verify("test", &expected, &actual[..1]).is_err());
    }

    #[test]
    fn robust_median_for_smoke_and_standard_trials() {
        assert_eq!(median_ms(&mut [5.0, 1.0]), 3.0);
        assert_eq!(median_ms(&mut [6.0, 1.0, 70.0, 3.0, 4.0]), 4.0);
    }
}
