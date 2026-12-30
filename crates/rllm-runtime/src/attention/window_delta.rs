//! CUDA launchers for speculative DeltaNet windows.
use crate::Result;
use crate::step::Step;
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg,
};
use std::sync::Arc;

/// A DeltaNet journal entry has one decay, 128 keys and 128 deltas per head.
pub const DELTA_JOURNAL_FLOATS_PER_ROW: usize = 32 * 257;
#[cfg(test)]
const DELTA_STATE_FLOATS: usize = 32 * 128 * 128;

#[derive(Clone)]
pub(crate) struct WindowDeltaOps {
    pub(crate) delta_window_rows: CudaFunction,
    pub(crate) delta_commit_rows: CudaFunction,
    pub(crate) delta_conv_window_rows: CudaFunction,
    pub(crate) delta_conv_commit_rows: CudaFunction,
}

impl WindowDeltaOps {
    pub(crate) fn new(module: &Arc<CudaModule>) -> Result<Self> {
        Ok(Self {
            delta_window_rows: module.load_function("delta_window_rows")?,
            delta_commit_rows: module.load_function("delta_commit_rows")?,
            delta_conv_window_rows: module.load_function("delta_conv_window_rows")?,
            delta_conv_commit_rows: module.load_function("delta_conv_commit_rows")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_window_rows(
        &self,
        stream: &Arc<CudaStream>,
        qkv: &CudaSlice<u16>,
        a: &CudaSlice<u16>,
        beta: &CudaSlice<u16>,
        log_a: &CudaSlice<u16>,
        bias: &CudaSlice<u16>,
        step: &Step<'_>,
        state: &CudaView<'_, u8>,
        out: &mut CudaSlice<u16>,
        journal: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let input = step.input();
        let mut call = stream.launch_builder(&self.delta_window_rows);
        call.arg(qkv)
            .arg(a)
            .arg(beta)
            .arg(log_a)
            .arg(bias)
            .arg(&input)
            .arg(state)
            .arg(out)
            .arg(journal);
        // SAFETY: the launch dimensions and arguments match delta_window_rows.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, 4 * step.rows as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    pub(crate) fn delta_commit_rows(
        &self,
        stream: &Arc<CudaStream>,
        step: &Step<'_>,
        state: &CudaView<'_, u8>,
        accepted: &CudaSlice<i32>,
        journal: &CudaSlice<f32>,
    ) -> Result<()> {
        let input = step.input();
        let mut call = stream.launch_builder(&self.delta_commit_rows);
        call.arg(&input).arg(state).arg(accepted).arg(journal);
        // SAFETY: the launch dimensions and arguments match delta_commit_rows.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, 4 * step.rows as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    pub(crate) fn delta_conv_window_rows(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        step: &Step<'_>,
        state: &CudaView<'_, u8>,
        y: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let input = step.input();
        let mut call = stream.launch_builder(&self.delta_conv_window_rows);
        call.arg(x).arg(w).arg(&input).arg(state).arg(y);
        // SAFETY: the launch dimensions and arguments match delta_conv_window_rows.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, step.rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    pub(crate) fn delta_conv_commit_rows(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<u16>,
        step: &Step<'_>,
        state: &CudaView<'_, u8>,
        accepted: &CudaSlice<i32>,
    ) -> Result<()> {
        let input = step.input();
        let mut call = stream.launch_builder(&self.delta_conv_commit_rows);
        call.arg(x).arg(&input).arg(state).arg(accepted);
        // SAFETY: the launch dimensions and arguments match delta_conv_commit_rows.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, step.rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }
}

// The kernels as they were before the ones above, copied. Compiled only by the regression test.
#[cfg(test)]
const OLD_DELTA_ROWS_CU: &str = r###"
extern "C" __global__ void old_delta_step_one(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ beta,
    const B* __restrict__ log_a, const B* __restrict__ bias,
    float* __restrict__ state, B* __restrict__ out
) {
    int h = blockIdx.x, lane = threadIdx.x;
    int j = blockIdx.y * 32 + lane;
    int kh_base = (h >> 1) * 128;
    __shared__ float sq[128], sk[128];
    float x0 = f(qkv[kh_base + lane]);
    float x1 = f(qkv[kh_base + lane + 32]);
    float x2 = f(qkv[kh_base + lane + 64]);
    float x3 = f(qkv[kh_base + lane + 96]);
    float y0 = f(qkv[2048 + kh_base + lane]);
    float y1 = f(qkv[2048 + kh_base + lane + 32]);
    float y2 = f(qkv[2048 + kh_base + lane + 64]);
    float y3 = f(qkv[2048 + kh_base + lane + 96]);
    // Exact 128-lane tree reduction order matching delta_scan (no FMA contraction across squares).
    float q0 = __fmul_rn(x0, x0), q1 = __fmul_rn(x1, x1), q2 = __fmul_rn(x2, x2), q3 = __fmul_rn(x3, x3);
    float k0 = __fmul_rn(y0, y0), k1 = __fmul_rn(y1, y1), k2 = __fmul_rn(y2, y2), k3 = __fmul_rn(y3, y3);
    float qsum = (q0 + q2) + (q1 + q3);
    float ksum = (k0 + k2) + (k1 + k3);
    for (int stride = 16; stride > 0; stride >>= 1) {
        qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, stride);
        ksum += __shfl_down_sync(0xFFFFFFFFu, ksum, stride);
    }
    float q_tot = __shfl_sync(0xFFFFFFFFu, qsum, 0);
    float k_tot = __shfl_sync(0xFFFFFFFFu, ksum, 0);
    float q_inv = rsqrtf(q_tot + 1e-6f);
    float q_rs128 = rsqrtf(128.f);
    float k_sc = rsqrtf(k_tot + 1e-6f);
    sq[lane] = (x0 * q_inv) * q_rs128;
    sq[lane + 32] = (x1 * q_inv) * q_rs128;
    sq[lane + 64] = (x2 * q_inv) * q_rs128;
    sq[lane + 96] = (x3 * q_inv) * q_rs128;
    sk[lane] = y0 * k_sc;
    sk[lane + 32] = y1 * k_sc;
    sk[lane + 64] = y2 * k_sc;
    sk[lane + 96] = y3 * k_sc;
    float z = f(a[h]) + f(bias[h]);
    float dt = z > 20.f ? z : log1pf(expf(z));
    float decay = expf(-expf(f(log_a[h])) * dt);
    float rate = f(b(sigmoid(f(beta[h]))));
    __syncwarp();
    float mem = 0.f;
    float column[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) {
        float c = __fmul_rn(state[(h * 128 + i) * 128 + j], decay);
        column[i] = c;
        mem += c * sk[i];
    }
    float delta = (f(qkv[4096 + h * 128 + j]) - mem) * rate;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 128; i++) {
        float c = column[i] + sk[i] * delta;
        state[(h * 128 + i) * 128 + j] = c;
        sum += c * sq[i];
    }
    out[h * 128 + j] = b(sum);
}

// Four-warp 128-thread M=1 DeltaNet step across (32, 4, 1) CTAs (32 rows/warp -> 4x MLP & lower registers).
// Grid = (32, 4, 1), Block = (128, 1, 1).
__device__ __forceinline__ void old_old_old_delta_step_one_fast_impl(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ beta,
    const B* __restrict__ log_a, const B* __restrict__ bias,
    float* __restrict__ state, B* __restrict__ out
) {
    int h = blockIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = (blockIdx.y & 3) * 32 + lane;
    int kh_base = (h >> 1) * 128;
    // A warp may store its `s_sum` while another still reads `s_mem`, so they cannot be one array.
    __shared__ float sq[128], sk[128], s_mem[4][32], s_sum[4][32], s_decay, s_rate;

    if (warp_id == 0) {
        float x0 = f(qkv[kh_base + lane]);
        float x1 = f(qkv[kh_base + lane + 32]);
        float x2 = f(qkv[kh_base + lane + 64]);
        float x3 = f(qkv[kh_base + lane + 96]);
        float y0 = f(qkv[2048 + kh_base + lane]);
        float y1 = f(qkv[2048 + kh_base + lane + 32]);
        float y2 = f(qkv[2048 + kh_base + lane + 64]);
        float y3 = f(qkv[2048 + kh_base + lane + 96]);
        float q0 = __fmul_rn(x0, x0), q1 = __fmul_rn(x1, x1), q2 = __fmul_rn(x2, x2), q3 = __fmul_rn(x3, x3);
        float k0 = __fmul_rn(y0, y0), k1 = __fmul_rn(y1, y1), k2 = __fmul_rn(y2, y2), k3 = __fmul_rn(y3, y3);
        float qsum = (q0 + q2) + (q1 + q3);
        float ksum = (k0 + k2) + (k1 + k3);
        for (int stride = 16; stride > 0; stride >>= 1) {
            qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, stride);
            ksum += __shfl_down_sync(0xFFFFFFFFu, ksum, stride);
        }
        float q_tot = __shfl_sync(0xFFFFFFFFu, qsum, 0);
        float k_tot = __shfl_sync(0xFFFFFFFFu, ksum, 0);
        float q_inv = rsqrtf(q_tot + 1e-6f);
        float q_rs128 = rsqrtf(128.f);
        float k_sc = rsqrtf(k_tot + 1e-6f);
        sq[lane] = (x0 * q_inv) * q_rs128;
        sq[lane + 32] = (x1 * q_inv) * q_rs128;
        sq[lane + 64] = (x2 * q_inv) * q_rs128;
        sq[lane + 96] = (x3 * q_inv) * q_rs128;
        sk[lane] = y0 * k_sc;
        sk[lane + 32] = y1 * k_sc;
        sk[lane + 64] = y2 * k_sc;
        sk[lane + 96] = y3 * k_sc;
        if (lane == 0) {
            float z = f(a[h]) + f(bias[h]);
            float dt = z > 20.f ? z : log1pf(expf(z));
            s_decay = expf(-expf(f(log_a[h])) * dt);
            s_rate = f(b(sigmoid(f(beta[h]))));
        }
    }
    __syncthreads();

    float decay = s_decay;
    float rate = s_rate;
    int row_base = warp_id * 32;
    float column[32];
    float mem_part = 0.f;
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        float c = __fmul_rn(state[(h * 128 + row_base + r) * 128 + j], decay);
        column[r] = c;
        mem_part += c * sk[row_base + r];
    }
    s_mem[warp_id][lane] = mem_part;
    __syncthreads();

    float mem = (s_mem[0][lane] + s_mem[1][lane]) + (s_mem[2][lane] + s_mem[3][lane]);
    float delta = (f(qkv[4096 + h * 128 + j]) - mem) * rate;
    float sum_part = 0.f;
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        float c = column[r] + sk[row_base + r] * delta;
        state[(h * 128 + row_base + r) * 128 + j] = c;
        sum_part += c * sq[row_base + r];
    }
    s_sum[warp_id][lane] = sum_part;
    __syncthreads();

    if (warp_id == 0) {
        float sum = (s_sum[0][lane] + s_sum[1][lane]) + (s_sum[2][lane] + s_sum[3][lane]);
        out[h * 128 + j] = b(sum);
    }
}

extern "C" __global__ void old_old_delta_step_one_fast(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ beta,
    const B* __restrict__ log_a, const B* __restrict__ bias,
    float* __restrict__ state, B* __restrict__ out
) {
    old_old_old_delta_step_one_fast_impl(qkv, a, beta, log_a, bias, state, out);
}

// Grid = (32, 4 * rows, 1), Block = (128, 1, 1). Four rows of blocks per group.
extern "C" __global__ void old_delta_step_rows(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ beta,
    const B* __restrict__ log_a, const B* __restrict__ bias,
    const StepRows* __restrict__ d, const unsigned long long* __restrict__ state,
    B* __restrict__ out
) {
    int g = blockIdx.y >> 2;
    for (int i = 0; i < d->count[g]; i++) {
        int t = d->first[g] + i;
        // The shared arrays of the position before this one are still being read.
        __syncthreads();
        old_old_old_delta_step_one_fast_impl(qkv + t * 8192, a + t * 32, beta + t * 32, log_a, bias,
                                 (float*)state[16 + g], out + t * 4096);
    }
}

"###;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::{
        Regime,
        testing::{noise, upload},
    };
    use cudarc::driver::{CudaContext, DevicePtr};

    #[allow(clippy::too_many_arguments)]
    fn launch_delta(
        stream: &Arc<CudaStream>,
        fun: &CudaFunction,
        qkv: &CudaSlice<u16>,
        a: &CudaSlice<u16>,
        beta: &CudaSlice<u16>,
        log_a: &CudaSlice<u16>,
        bias: &CudaSlice<u16>,
        step: &Step<'_>,
        state: &CudaView<'_, u8>,
        out: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let input = step.input();
        let mut call = stream.launch_builder(fun);
        call.arg(qkv)
            .arg(a)
            .arg(beta)
            .arg(log_a)
            .arg(bias)
            .arg(&input)
            .arg(state)
            .arg(out);
        // SAFETY: the test launch uses the kernel's documented grid and buffer layouts.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, 4 * step.rows as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_plain_delta_kernels_are_as_before() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: all device work is complete before host copies are made.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let current = super::super::attention_module(&ctx, &crate::kv_format::BF16, 0)?;
        let old =
            super::super::compile_attention(&ctx, &crate::kv_format::BF16, 0, OLD_DELTA_ROWS_CU)?;
        let current_fn = current.load_function("delta_step_rows")?;
        let old_fn = old.load_function("old_delta_step_rows")?;
        for (scale_no, scale) in [1e-3f32, 1.0, 1e3].into_iter().enumerate() {
            let initial: Vec<f32> = (0..super::super::STATE)
                .map(|i| ((i % 37) as f32 - 18.0) * 0.01 * scale)
                .collect();
            for n in 1..=4 {
                let current_state = stream.clone_htod(&initial)?;
                let old_state = stream.clone_htod(&initial)?;
                for round in 0..8 {
                    let seed = 10_000 + (scale_no * 100 + n * 10 + round) as u64;
                    let qkv = noise(&stream, n * 8192, seed)?;
                    let a = noise(&stream, n * 32, seed + 1)?;
                    let beta = noise(&stream, n * 32, seed + 2)?;
                    let log_a = noise(&stream, 32, seed + 3)?;
                    let bias = noise(&stream, 32, seed + 4)?;
                    let current_ptr = current_state.device_ptr(&stream).0;
                    let old_ptr = old_state.device_ptr(&stream).0;
                    let input = upload(&stream, |d| {
                        d.group(0, 0, n);
                        d.state(0, 0, &[0, current_ptr]);
                    })?;
                    let old_input = upload(&stream, |d| {
                        d.group(0, 0, n);
                        d.state(0, 0, &[0, old_ptr]);
                    })?;
                    let step = Step::new(&input, n, Regime::of([0], 2048, true));
                    let old_step = Step::new(&old_input, n, Regime::of([0], 2048, true));
                    let mut current_out = stream.alloc_zeros::<u16>(n * 4096)?;
                    let mut old_out = stream.alloc_zeros::<u16>(n * 4096)?;
                    launch_delta(
                        &stream,
                        &current_fn,
                        &qkv,
                        &a,
                        &beta,
                        &log_a,
                        &bias,
                        &step,
                        &step.state(0),
                        &mut current_out,
                    )?;
                    launch_delta(
                        &stream,
                        &old_fn,
                        &qkv,
                        &a,
                        &beta,
                        &log_a,
                        &bias,
                        &old_step,
                        &old_step.state(0),
                        &mut old_out,
                    )?;
                    assert_eq!(
                        stream.clone_dtoh(&current_out)?,
                        stream.clone_dtoh(&old_out)?,
                        "plain DeltaNet output changed at scale={scale} n={n} round={round}"
                    );
                    assert_eq!(
                        stream.clone_dtoh(&current_state)?,
                        stream.clone_dtoh(&old_state)?,
                        "plain DeltaNet state changed at scale={scale} n={n} round={round}"
                    );
                }
            }
        }
        ctx.check_err()?;
        Ok(())
    }

    /// As above for the two kernels of one token, which prompts and steps without graphs use.
    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_plain_delta_kernels_of_one_token_are_as_before() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: all device work is complete before host copies are made.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let format = &crate::kv_format::BF16;
        let current = super::super::attention_module(&ctx, format, 0)?;
        let old = super::super::compile_attention(&ctx, format, 0, OLD_DELTA_ROWS_CU)?;
        for (name, old_name, block) in [
            ("delta_step_one", "old_delta_step_one", 32),
            ("delta_step_one_fast", "old_old_delta_step_one_fast", 128),
        ] {
            let kernels = [current.load_function(name)?, old.load_function(old_name)?];
            for (scale_no, scale) in [1e-3f32, 1.0, 1e3].into_iter().enumerate() {
                let initial: Vec<f32> = (0..super::super::STATE)
                    .map(|i| ((i % 37) as f32 - 18.0) * 0.01 * scale)
                    .collect();
                let mut states = [stream.clone_htod(&initial)?, stream.clone_htod(&initial)?];
                for round in 0..16 {
                    let seed = 20_000 + (scale_no * 100 + round * 5) as u64;
                    let qkv = noise(&stream, 8192, seed)?;
                    let a = noise(&stream, 32, seed + 1)?;
                    let beta = noise(&stream, 32, seed + 2)?;
                    let log_a = noise(&stream, 32, seed + 3)?;
                    let bias = noise(&stream, 32, seed + 4)?;
                    let mut outs = Vec::new();
                    for (kernel, state) in kernels.iter().zip(&mut states) {
                        let mut out = stream.alloc_zeros::<u16>(4096)?;
                        let mut call = stream.launch_builder(kernel);
                        call.arg(&qkv).arg(&a).arg(&beta).arg(&log_a).arg(&bias);
                        call.arg(state).arg(&mut out);
                        // SAFETY: the grid and the buffers are those of `AttentionOps::delta`.
                        unsafe {
                            call.launch(LaunchConfig {
                                grid_dim: (32, 4, 1),
                                block_dim: (block, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                        }
                        outs.push(stream.clone_dtoh(&out)?);
                    }
                    let what = format!("{name} scale={scale} round={round}");
                    assert!(outs[0].iter().any(|v| v & 0x7fff != 0), "{what}: all zero");
                    assert!(outs[0] == outs[1], "{what}: another output");
                    let [new, before] = &states;
                    let bits = |state: &CudaSlice<f32>| -> Result<Vec<u32>> {
                        let state = stream.clone_dtoh(state)?;
                        Ok(state.into_iter().map(f32::to_bits).collect())
                    };
                    assert!(bits(new)? == bits(before)?, "{what}: another state");
                }
            }
            println!("AS BEFORE {name}");
        }
        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_delta_window_and_commit_methods() -> Result<()> {
        use crate::{attention::testing, exec::AuxBranch, workspace};
        use sha2::{Digest, Sha256};

        let ctx = CudaContext::new(0)?;
        // SAFETY: all work is joined before state snapshots are copied to the host.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let mut ops = super::super::AttentionOps::new(stream.clone(), &testing::config()?)?;
        let weights = testing::delta(&stream, 910)?;
        let mut aux = AuxBranch::new(&ctx)?;
        let digest = |cache: &super::super::DeltaCache| -> Result<Vec<u8>> {
            let mut hash = Sha256::new();
            cache.digest(&stream, &mut hash)?;
            Ok(hash.finalize().to_vec())
        };
        let copy_cache = |ops: &super::super::AttentionOps,
                          stream: &Arc<CudaStream>,
                          from: &super::super::DeltaCache|
         -> Result<super::super::DeltaCache> {
            let mut to = ops.delta_cache()?;
            stream.memcpy_dtod(&*from.conv, to.conv.write())?;
            stream.memcpy_dtod(&*from.state, to.state.write())?;
            Ok(to)
        };
        for n in 1..=4 {
            for k in 1..=n {
                for repeat in 0..2 {
                    let mut base = ops.delta_cache()?;
                    let conv_init = noise(
                        &stream,
                        base.conv.len(),
                        9_200 + (n * 10 + k + repeat) as u64,
                    )?;
                    stream.memcpy_dtod(&conv_init, base.conv.write())?;
                    let state_host: Vec<f32> = (0..super::super::STATE)
                        .map(|i| ((i % 29) as f32 - 14.0) * 1e-3)
                        .collect();
                    stream.memcpy_htod(&state_host, base.state.write())?;
                    let window = copy_cache(&ops, &stream, &base)?;
                    let full = copy_cache(&ops, &stream, &base)?;
                    let x = noise(&stream, n * 2048, 1_000 + (n * 10 + repeat) as u64)?;
                    let make_input = |cache: &super::super::DeltaCache, count: usize| {
                        upload(&stream, |d| {
                            d.group(0, 0, count);
                            d.state(0, 0, &cache.pointers(&stream));
                        })
                    };
                    let window_input = make_input(&window, n)?;
                    let full_input = make_input(&full, n)?;
                    let regime = ops.regime([0]);
                    let window_step = Step::new(&window_input, n, regime);
                    let full_step = Step::new(&full_input, n, regime);
                    let before = digest(&window)?;
                    let mut qkv = workspace::uninit::<u16>(&stream, n * 8192)?;
                    let mut journal =
                        stream.alloc_zeros::<f32>(n * DELTA_JOURNAL_FLOATS_PER_ROW)?;
                    let got = stream.clone_dtoh(&*ops.delta_window(
                        &x,
                        &weights,
                        &window_step,
                        0,
                        &mut aux,
                        &mut qkv,
                        &mut journal,
                    )?)?;
                    let after_window = digest(&window)?;
                    assert_eq!(before, after_window, "window changed state at n={n} k={k}");
                    let want = stream
                        .clone_dtoh(&*ops.delta_rows(&x, &weights, &full_step, 0, &mut aux)?)?;
                    assert_eq!(got, want, "window output at n={n} k={k} repeat={repeat}");

                    let accepted = stream.clone_htod(
                        &std::iter::once(k as i32)
                            .chain(std::iter::repeat(0))
                            .take(16)
                            .collect::<Vec<_>>(),
                    )?;
                    ops.delta_commit(&qkv, &window_step, 0, &accepted, &journal)?;

                    let control_k = copy_cache(&ops, &stream, &base)?;
                    let input_k = make_input(&control_k, k)?;
                    let step_k = Step::new(&input_k, k, ops.regime([0]));
                    let mut xk = stream.alloc_zeros::<u16>(k * 2048)?;
                    stream.memcpy_dtod(&x.slice(..k * 2048), &mut xk)?;
                    ops.delta_rows(&xk, &weights, &step_k, 0, &mut aux)?;
                    assert_eq!(
                        digest(&window)?,
                        digest(&control_k)?,
                        "commit state at n={n} k={k}"
                    );

                    if k < n {
                        let control_n = copy_cache(&ops, &stream, &base)?;
                        let input_n = make_input(&control_n, n)?;
                        let step_n = Step::new(&input_n, n, ops.regime([0]));
                        ops.delta_rows(&x, &weights, &step_n, 0, &mut aux)?;
                        assert_ne!(
                            digest(&window)?,
                            digest(&control_n)?,
                            "n commit did not differ at n={n} k={k}"
                        );
                    }
                }
            }
        }
        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_delta_window_commit_rows() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let plain = super::super::attention_module(&ctx, &crate::kv_format::BF16, 0)?;
        let window = super::super::compile_attention(
            &ctx,
            &crate::kv_format::BF16,
            0,
            include_str!("window_delta.cu"),
        )?;
        let plain_fn = plain.load_function("delta_step_rows")?;
        let window_fn = window.load_function("delta_window_rows")?;
        let commit_fn = window.load_function("delta_commit_rows")?;
        let counts = [1usize, 4, 2, 3];
        let rows: usize = counts.iter().sum();
        let qkv = noise(&stream, rows * 8192, 11)?;
        let a = noise(&stream, rows * 32, 12)?;
        let beta = noise(&stream, rows * 32, 13)?;
        let log_a = noise(&stream, 32, 14)?;
        let bias = noise(&stream, 32, 15)?;
        let init: Vec<f32> = (0..DELTA_STATE_FLOATS)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.01)
            .collect();
        let plain_states: Vec<_> = (0..counts.len())
            .map(|_| stream.clone_htod(&init))
            .collect::<std::result::Result<_, _>>()?;
        let win_states: Vec<_> = (0..counts.len())
            .map(|_| stream.clone_htod(&init))
            .collect::<std::result::Result<_, _>>()?;
        let plain_ptrs: Vec<_> = plain_states
            .iter()
            .map(|s| s.device_ptr(&stream).0)
            .collect();
        let win_ptrs: Vec<_> = win_states.iter().map(|s| s.device_ptr(&stream).0).collect();
        let input = upload(&stream, |d| {
            let mut first = 0;
            for (g, &n) in counts.iter().enumerate() {
                d.group(g, first, n);
                d.state(0, g, &[0, plain_ptrs[g]]);
                first += n;
            }
        })?;
        let step = Step::new(&input, rows, Regime::of([0], 2048, true));
        let mut plain_out = stream.alloc_zeros::<u16>(rows * 4096)?;
        launch_delta(
            &stream,
            &plain_fn,
            &qkv,
            &a,
            &beta,
            &log_a,
            &bias,
            &step,
            &step.state(0),
            &mut plain_out,
        )?;
        let mut journal = stream.alloc_zeros::<f32>(rows * DELTA_JOURNAL_FLOATS_PER_ROW)?;
        let mut win_out = stream.alloc_zeros::<u16>(rows * 4096)?;
        let input_win = upload(&stream, |d| {
            let mut first = 0;
            for (g, &n) in counts.iter().enumerate() {
                d.group(g, first, n);
                d.state(0, g, &[0, win_ptrs[g]]);
                first += n;
            }
        })?;
        let win_step = Step::new(&input_win, rows, Regime::of([0], 2048, true));
        let state_before: Vec<_> = win_states
            .iter()
            .map(|s| stream.clone_dtoh(s))
            .collect::<std::result::Result<_, _>>()?;
        let state_view = win_step.state(0);
        let view = win_step.input();
        let mut call = stream.launch_builder(&window_fn);
        call.arg(&qkv)
            .arg(&a)
            .arg(&beta)
            .arg(&log_a)
            .arg(&bias)
            .arg(&view)
            .arg(&state_view)
            .arg(&mut win_out)
            .arg(&mut journal);
        // SAFETY: the test launch uses the kernel's documented grid and buffer layouts.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (32, 4 * rows as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        assert_eq!(stream.clone_dtoh(&win_out)?, stream.clone_dtoh(&plain_out)?);
        for (state, before) in win_states.iter().zip(state_before) {
            assert_eq!(stream.clone_dtoh(state)?, before);
        }

        let accepted_host = [1i32, 3, 1, 2]
            .into_iter()
            .chain(std::iter::repeat(0))
            .take(16)
            .collect::<Vec<_>>();
        let accepted = stream.clone_htod(&accepted_host)?;
        let commit_view = win_step.state(0);
        let commit_input = win_step.input();
        let mut commit = stream.launch_builder(&commit_fn);
        commit
            .arg(&commit_input)
            .arg(&commit_view)
            .arg(&accepted)
            .arg(&journal);
        // SAFETY: the test launch uses the kernel's documented grid and buffer layouts.
        unsafe {
            commit.launch(LaunchConfig {
                grid_dim: (32, 4 * rows as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let control_states: Vec<_> = (0..counts.len())
            .map(|_| stream.clone_htod(&init))
            .collect::<std::result::Result<_, _>>()?;
        let control_ptrs: Vec<_> = control_states
            .iter()
            .map(|s| s.device_ptr(&stream).0)
            .collect();
        let control_input = upload(&stream, |d| {
            let mut first = 0;
            for (g, (&n, k)) in counts.iter().zip([1usize, 3, 1, 2]).enumerate() {
                d.group(g, first, k);
                d.state(0, g, &[0, control_ptrs[g]]);
                first += n;
            }
        })?;
        let control_step = Step::new(&control_input, rows, Regime::of([0], 2048, true));
        let mut control_out = stream.alloc_zeros::<u16>(rows * 4096)?;
        launch_delta(
            &stream,
            &plain_fn,
            &qkv,
            &a,
            &beta,
            &log_a,
            &bias,
            &control_step,
            &control_step.state(0),
            &mut control_out,
        )?;
        for (window, control) in win_states.iter().zip(control_states) {
            let got = stream.clone_dtoh(window)?;
            let want = stream.clone_dtoh(&control)?;
            if got != want {
                let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap();
                panic!("state mismatch at {at}: got {} want {}", got[at], want[at]);
            }
        }
        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_delta_window_medians() -> Result<()> {
        use std::time::Instant;

        let ctx = CudaContext::new(0)?;
        // SAFETY: each timing sample synchronizes before and after its 30 launches.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let plain = super::super::attention_module(&ctx, &crate::kv_format::BF16, 0)?;
        let window = super::super::compile_attention(
            &ctx,
            &crate::kv_format::BF16,
            0,
            include_str!("window_delta.cu"),
        )?;
        let plain_fn = plain.load_function("delta_step_rows")?;
        let window_fn = window.load_function("delta_window_rows")?;
        let commit_fn = window.load_function("delta_commit_rows")?;
        for counts in [vec![1usize], vec![2], vec![3], vec![4], vec![4, 4, 4, 4]] {
            let rows: usize = counts.iter().sum();
            let qkv = noise(&stream, rows * 8192, 7_100 + rows as u64)?;
            let a = noise(&stream, rows * 32, 7_200 + rows as u64)?;
            let beta = noise(&stream, rows * 32, 7_300 + rows as u64)?;
            let log_a = noise(&stream, 32, 7_400)?;
            let bias = noise(&stream, 32, 7_500)?;
            let states: Vec<_> = (0..counts.len())
                .map(|g| stream.clone_htod(&vec![0.001f32 * (g as f32 + 1.0); super::super::STATE]))
                .collect::<std::result::Result<_, _>>()?;
            let ptrs: Vec<_> = states.iter().map(|s| s.device_ptr(&stream).0).collect();
            let input = upload(&stream, |d| {
                let mut first = 0;
                for (g, &n) in counts.iter().enumerate() {
                    d.group(g, first, n);
                    d.state(0, g, &[0, ptrs[g]]);
                    first += n;
                }
            })?;
            let step = Step::new(&input, rows, Regime::of([0], 2048, true));
            let mut out = stream.alloc_zeros::<u16>(rows * 4096)?;
            let mut journal = stream.alloc_zeros::<f32>(rows * DELTA_JOURNAL_FLOATS_PER_ROW)?;
            let accepted = stream.clone_htod(
                &counts
                    .iter()
                    .copied()
                    .chain(std::iter::repeat(0))
                    .take(16)
                    .map(|n| n as i32)
                    .collect::<Vec<_>>(),
            )?;
            let mut sample = |kind: &str| -> Result<u128> {
                stream.synchronize()?;
                let start = Instant::now();
                for _ in 0..30 {
                    match kind {
                        "rows" => launch_delta(
                            &stream,
                            &plain_fn,
                            &qkv,
                            &a,
                            &beta,
                            &log_a,
                            &bias,
                            &step,
                            &step.state(0),
                            &mut out,
                        )?,
                        "window" => {
                            let view = step.input();
                            let state = step.state(0);
                            let mut call = stream.launch_builder(&window_fn);
                            call.arg(&qkv)
                                .arg(&a)
                                .arg(&beta)
                                .arg(&log_a)
                                .arg(&bias)
                                .arg(&view)
                                .arg(&state)
                                .arg(&mut out)
                                .arg(&mut journal);
                            // SAFETY: the timing launch uses the documented grid and buffers.
                            unsafe {
                                call.launch(LaunchConfig {
                                    grid_dim: (32, 4 * rows as u32, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                            }
                        }
                        _ => {
                            let view = step.input();
                            let state = step.state(0);
                            let mut call = stream.launch_builder(&commit_fn);
                            call.arg(&view).arg(&state).arg(&accepted).arg(&journal);
                            // SAFETY: the timing launch uses the documented grid and buffers.
                            unsafe {
                                call.launch(LaunchConfig {
                                    grid_dim: (32, 4 * rows as u32, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                            }
                        }
                    }
                }
                stream.synchronize()?;
                Ok(start.elapsed().as_nanos())
            };
            let mut rows_ns = Vec::with_capacity(100);
            let mut window_ns = Vec::with_capacity(100);
            let mut commit_ns = Vec::with_capacity(100);
            for _ in 0..100 {
                rows_ns.push(sample("rows")?);
                window_ns.push(sample("window")?);
                commit_ns.push(sample("commit")?);
            }
            rows_ns.sort_unstable();
            window_ns.sort_unstable();
            commit_ns.sort_unstable();
            println!(
                "DELTA WINDOW MEDIAN groups={} rows={} delta_rows_ns={} delta_window_ns={} delta_commit_ns={}",
                counts.len(),
                rows,
                rows_ns[50],
                window_ns[50],
                commit_ns[50]
            );
        }
        ctx.check_err()?;
        Ok(())
    }
}
