// Qwen4-35B-A3B, batch one. Values crossing BF16 operator boundaries
// are rounded separately, including the two products of a rotary pair.
using B = unsigned short;
__device__ float f(B x) { return bf16_to_f32(x); }
__device__ B b(float x) { return f32_to_bf16_rne(x); }
__device__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// Keep the recurrent update in one function so all DeltaNet paths contract it
// in the same order.
__device__ __forceinline__ float delta_state_update(float c, float sk, float delta) {
    return fmaf(sk, delta, c);
}

// History is channel-major and includes the current projection.
__device__ __forceinline__ void delta_conv_impl(const B* x, const B* w, B* history, B* y, int n) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    B v[4];
    for(int j=0;j<4;j++) v[j]=history[c*4+j];
    for(int t=0;t<n;t++) {
        for(int j=0;j<3;j++) v[j]=v[j+1];
        v[3]=x[t*8192+c];
        float sum=0;
        for(int j=0;j<4;j++) sum+=f(v[j])*f(w[c*4+j]);
        float z=f(b(sum));
        y[t*8192+c]=b(z*sigmoid(z));
    }
    for(int j=0;j<4;j++) history[c*4+j]=v[j];
}

extern "C" __global__ void delta_conv(const B* x, const B* w, B* history, B* y, int n) {
    delta_conv_impl(x, w, history, y, n);
}

// The rows of a decode step, see `StepRows`. `state` holds the addresses of the recurrent state
// or KV arrays of one layer: 4 kinds, 16 groups each. The positions of one group run in order.
// Grid = (32, rows, 1), Block = (256, 1, 1). One column of blocks per group.
extern "C" __global__ void delta_conv_rows(const B* x, const B* w, const StepRows* d,
    const unsigned long long* state, B* y) {
    int g = blockIdx.y, n = d->count[g];
    if (n == 0) return;
    size_t at = (size_t)d->first[g] * 8192;
    delta_conv_impl(x + at, w, (B*)state[g], y + at, n);
}

// Bit-exact tiled FIR depthwise convolution (4 channels/thread via uint2) across prefill (`n > 1`).
// Grid = (8, cdiv(n, 32), 1), Block = (256, 1, 1).
extern "C" __global__ void delta_conv_parallel(
    const B* __restrict__ x, const B* __restrict__ w, const B* __restrict__ history,
    B* __restrict__ y, int n
) {
    int c4 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    int t0 = (int)blockIdx.y * 32;
    int t_end = min(n, t0 + 32);

    uint4 w01 = *(const uint4*)(&w[c4 * 4]);
    uint4 w23 = *(const uint4*)(&w[c4 * 4 + 8]);
    unsigned int w_words[8] = {w01.x, w01.y, w01.z, w01.w, w23.x, w23.y, w23.z, w23.w};
    float wf[4][4];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        wf[ch][0] = f((B)(w_words[ch * 2] & 0xFFFFu));
        wf[ch][1] = f((B)(w_words[ch * 2] >> 16));
        wf[ch][2] = f((B)(w_words[ch * 2 + 1] & 0xFFFFu));
        wf[ch][3] = f((B)(w_words[ch * 2 + 1] >> 16));
    }

    B v[4][4];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) v[ch][0] = 0;
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        int st = t0 - 4 + k;
        if (st < 0) {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                v[ch][k] = history[(c4 + ch) * 4 + 4 + st];
            }
        } else {
            uint2 xv = *(const uint2*)(&x[(size_t)st * 8192 + c4]);
            v[0][k] = (B)(xv.x & 0xFFFFu);
            v[1][k] = (B)(xv.x >> 16);
            v[2][k] = (B)(xv.y & 0xFFFFu);
            v[3][k] = (B)(xv.y >> 16);
        }
    }

    for (int t = t0; t < t_end; ++t) {
        uint2 xv = *(const uint2*)(&x[(size_t)t * 8192 + c4]);
        B cur[4] = {
            (B)(xv.x & 0xFFFFu),
            (B)(xv.x >> 16),
            (B)(xv.y & 0xFFFFu),
            (B)(xv.y >> 16),
        };
        B out_ch[4];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            v[ch][0] = v[ch][1];
            v[ch][1] = v[ch][2];
            v[ch][2] = v[ch][3];
            v[ch][3] = cur[ch];
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sum += f(v[ch][j]) * wf[ch][j];
            float z = f(b(sum));
            out_ch[ch] = b(z * sigmoid(z));
        }
        *(uint2*)(&y[(size_t)t * 8192 + c4]) = make_uint2(
            (unsigned int)out_ch[0] | ((unsigned int)out_ch[1] << 16),
            (unsigned int)out_ch[2] | ((unsigned int)out_ch[3] << 16)
        );
    }
}

// Updates channel-major conv history after `delta_conv_parallel` finishes reading initial history.
// Grid = (32, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void delta_conv_save_history(
    const B* __restrict__ x, B* __restrict__ history, int n
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    B old[4] = {history[c * 4 + 0], history[c * 4 + 1], history[c * 4 + 2], history[c * 4 + 3]};
    for (int j = 0; j < 4; j++) {
        int st = n - 4 + j;
        history[c * 4 + j] = (st < 0) ? old[4 + st] : x[(size_t)st * 8192 + c];
    }
}

// 8-warp barrier-free Q/K L2 normalization without unused `decay`/`rate` writes for Chunk-64 WY (`n > 256`).
// Grid = (cdiv(n, 8), 16, 1), Block = (256, 1, 1).
extern "C" __global__ void delta_prep_qk(
    const B* __restrict__ qkv, float* __restrict__ q_norm, float* __restrict__ k_norm, int n
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + warp_id, kh = blockIdx.y;
    if (t >= n) return;
    size_t in_base = (size_t)t * 8192 + (size_t)kh * 128 + lane;
    float x0 = f(qkv[in_base]);
    float x1 = f(qkv[in_base + 32]);
    float x2 = f(qkv[in_base + 64]);
    float x3 = f(qkv[in_base + 96]);
    float y0 = f(qkv[2048 + in_base]);
    float y1 = f(qkv[2048 + in_base + 32]);
    float y2 = f(qkv[2048 + in_base + 64]);
    float y3 = f(qkv[2048 + in_base + 96]);
    // Exact 128-lane tree reduction matching `delta_scan` (no FMA contraction across squares).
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
    size_t out_base = (size_t)t * 2048 + (size_t)kh * 128 + lane;
    q_norm[out_base] = (x0 * q_inv) * q_rs128;
    q_norm[out_base + 32] = (x1 * q_inv) * q_rs128;
    q_norm[out_base + 64] = (x2 * q_inv) * q_rs128;
    q_norm[out_base + 96] = (x3 * q_inv) * q_rs128;
    k_norm[out_base] = y0 * k_sc;
    k_norm[out_base + 32] = y1 * k_sc;
    k_norm[out_base + 64] = y2 * k_sc;
    k_norm[out_base + 96] = y3 * k_sc;
}

// Bit-exact fused `delta_conv_parallel` + `delta_prep_qk` for prefill (`n > 256`), emitting only V[n, 4096] + FP32 q_norm/k_norm.
// Grid = (8, cdiv(n, 32), 1), Block = (256, 1, 1).
extern "C" __global__ void delta_conv_and_prep_qk(
    const B* __restrict__ x, const B* __restrict__ w, const B* __restrict__ history,
    B* __restrict__ conv_v, float* __restrict__ q_norm, float* __restrict__ k_norm, int n
) {
    __shared__ __align__(16) float s_sq[8][128];
    int c4 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    int t0 = (int)blockIdx.y * 32;
    int t_end = min(n, t0 + 32);
    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;

    uint4 w01 = *(const uint4*)(&w[c4 * 4]);
    uint4 w23 = *(const uint4*)(&w[c4 * 4 + 8]);
    unsigned int w_words[8] = {w01.x, w01.y, w01.z, w01.w, w23.x, w23.y, w23.z, w23.w};
    float wf[4][4];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        wf[ch][0] = f((B)(w_words[ch * 2] & 0xFFFFu));
        wf[ch][1] = f((B)(w_words[ch * 2] >> 16));
        wf[ch][2] = f((B)(w_words[ch * 2 + 1] & 0xFFFFu));
        wf[ch][3] = f((B)(w_words[ch * 2 + 1] >> 16));
    }

    B v[4][4];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) v[ch][0] = 0;
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        int st = t0 - 4 + k;
        if (st < 0) {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                v[ch][k] = history[(c4 + ch) * 4 + 4 + st];
            }
        } else {
            uint2 xv = *(const uint2*)(&x[(size_t)st * 8192 + c4]);
            v[0][k] = (B)(xv.x & 0xFFFFu);
            v[1][k] = (B)(xv.x >> 16);
            v[2][k] = (B)(xv.y & 0xFFFFu);
            v[3][k] = (B)(xv.y >> 16);
        }
    }

    float q_rs128 = rsqrtf(128.f);
    for (int t = t0; t < t_end; ++t) {
        uint2 xv = *(const uint2*)(&x[(size_t)t * 8192 + c4]);
        B cur[4] = {
            (B)(xv.x & 0xFFFFu),
            (B)(xv.x >> 16),
            (B)(xv.y & 0xFFFFu),
            (B)(xv.y >> 16),
        };
        B out_ch[4];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            v[ch][0] = v[ch][1];
            v[ch][1] = v[ch][2];
            v[ch][2] = v[ch][3];
            v[ch][3] = cur[ch];
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sum += f(v[ch][j]) * wf[ch][j];
            float z = f(b(sum));
            out_ch[ch] = b(z * sigmoid(z));
        }
        if (blockIdx.x >= 4u) {
            *(uint2*)(&conv_v[(size_t)t * 4096 + (c4 - 4096)]) = make_uint2(
                (unsigned int)out_ch[0] | ((unsigned int)out_ch[1] << 16),
                (unsigned int)out_ch[2] | ((unsigned int)out_ch[3] << 16)
            );
        } else {
            float xf0 = f(out_ch[0]);
            float xf1 = f(out_ch[1]);
            float xf2 = f(out_ch[2]);
            float xf3 = f(out_ch[3]);
            *(float4*)(&s_sq[warp_id][lane * 4]) = make_float4(
                __fmul_rn(xf0, xf0), __fmul_rn(xf1, xf1),
                __fmul_rn(xf2, xf2), __fmul_rn(xf3, xf3)
            );
            __syncwarp();
            float q0 = s_sq[warp_id][lane];
            float q1 = s_sq[warp_id][lane + 32];
            float q2 = s_sq[warp_id][lane + 64];
            float q3 = s_sq[warp_id][lane + 96];
            float s = (q0 + q2) + (q1 + q3);
            for (int stride = 16; stride > 0; stride >>= 1) {
                s += __shfl_down_sync(0xFFFFFFFFu, s, stride);
            }
            float tot = __shfl_sync(0xFFFFFFFFu, s, 0);
            __syncwarp();
            if (blockIdx.x < 2u) {
                float q_inv = rsqrtf(tot + 1e-6f);
                *(float4*)(&q_norm[(size_t)t * 2048 + c4]) = make_float4(
                    (xf0 * q_inv) * q_rs128, (xf1 * q_inv) * q_rs128,
                    (xf2 * q_inv) * q_rs128, (xf3 * q_inv) * q_rs128
                );
            } else {
                float k_sc = rsqrtf(tot + 1e-6f);
                *(float4*)(&k_norm[(size_t)t * 2048 + (c4 - 2048)]) = make_float4(
                    xf0 * k_sc, xf1 * k_sc, xf2 * k_sc, xf3 * k_sc
                );
            }
        }
    }
}

// Multi-warp barrier-free precomputation of normalized Q/K and scalar decay/rate across prefill tokens.
// Grid = (cdiv(n, 4), 16, 1), Block = (128, 1, 1).
extern "C" __global__ void delta_prep(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ beta,
    const B* __restrict__ log_a, const B* __restrict__ bias,
    float* __restrict__ q_norm, float* __restrict__ k_norm,
    float* __restrict__ decay_out, float* __restrict__ rate_out, int n
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int t = blockIdx.x * 4 + warp_id, kh = blockIdx.y;
    if (t >= n) return;
    if (lane < 2) {
        int h = kh * 2 + lane;
        float z = f(a[(size_t)t * 32 + h]) + f(bias[h]);
        float dt = z > 20.f ? z : log1pf(expf(z));
        decay_out[(size_t)t * 32 + h] = expf(-expf(f(log_a[h])) * dt);
        rate_out[(size_t)t * 32 + h] = f(b(sigmoid(f(beta[(size_t)t * 32 + h]))));
    }
    size_t in_base = (size_t)t * 8192 + (size_t)kh * 128 + lane;
    float x0 = f(qkv[in_base]);
    float x1 = f(qkv[in_base + 32]);
    float x2 = f(qkv[in_base + 64]);
    float x3 = f(qkv[in_base + 96]);
    float y0 = f(qkv[2048 + in_base]);
    float y1 = f(qkv[2048 + in_base + 32]);
    float y2 = f(qkv[2048 + in_base + 64]);
    float y3 = f(qkv[2048 + in_base + 96]);
    // Exact 128-lane tree reduction matching `delta_scan` (no FMA contraction across squares).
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
    size_t out_base = (size_t)t * 2048 + (size_t)kh * 128 + lane;
    q_norm[out_base] = (x0 * q_inv) * q_rs128;
    q_norm[out_base + 32] = (x1 * q_inv) * q_rs128;
    q_norm[out_base + 64] = (x2 * q_inv) * q_rs128;
    q_norm[out_base + 96] = (x3 * q_inv) * q_rs128;
    k_norm[out_base] = y0 * k_sc;
    k_norm[out_base + 32] = y1 * k_sc;
    k_norm[out_base + 64] = y2 * k_sc;
    k_norm[out_base + 96] = y3 * k_sc;
}

// Warp-per-32-columns tiled DeltaNet prefill scan (128 CTAs across all SMs, bit-exact FP32 recurrence).
extern "C" __global__ void delta_scan_prepped(
    const B* __restrict__ qkv, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, const float* __restrict__ decay_in,
    const float* __restrict__ rate_in, float* __restrict__ state, B* __restrict__ out, int n
) {
    int h = blockIdx.x, lane = threadIdx.x;
    int j = blockIdx.y * 32 + lane;
    __shared__ float sq[16][128], sk[16][128], s_dec[16], s_rate[16];
    float column[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) column[i] = state[(h * 128 + i) * 128 + j];
    int kh_base = (h >> 1) * 128;
    for (int t0 = 0; t0 < n; t0 += 16) {
        int tile = min(16, n - t0);
        for (int idx = lane; idx < tile * 128; idx += 32) {
            int dt = idx >> 7, c = idx & 127;
            int kp = (t0 + dt) * 2048 + kh_base + c;
            sq[dt][c] = q_norm[kp];
            sk[dt][c] = k_norm[kp];
        }
        if (lane < tile) {
            int sp = (t0 + lane) * 32 + h;
            s_dec[lane] = decay_in[sp];
            s_rate[lane] = rate_in[sp];
        }
        __syncthreads();
        for (int dt = 0; dt < tile; dt++) {
            int t = t0 + dt;
            float decay = s_dec[dt];
            float rate = s_rate[dt];
            float mem = 0.f;
            #pragma unroll
            for (int i = 0; i < 128; i++) {
                float dc = __fmul_rn(column[i], decay);
                column[i] = dc;
                mem += dc * sk[dt][i];
            }
            float delta = (f(qkv[t * 8192 + 4096 + h * 128 + j]) - mem) * rate;
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 128; i++) {
                column[i] += sk[dt][i] * delta;
                sum += column[i] * sq[dt][i];
            }
            out[t * 4096 + h * 128 + j] = b(sum);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 128; i++) state[(h * 128 + i) * 128 + j] = column[i];
}

// One warp per 32 columns for M=1 decode (128 CTAs across 70 SMs, bit-exact with delta_scan).
// Grid = (32, 4, 1), Block = (32, 1, 1).
extern "C" __global__ void delta_step_one(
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
        float s = state[(h * 128 + i) * 128 + j];
        column[i] = __fmul_rn(s, decay);
        mem += column[i] * sk[i];
    }
    float delta = (f(qkv[4096 + h * 128 + j]) - mem) * rate;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 128; i++) {
        float c = delta_state_update(column[i], sk[i], delta);
        state[(h * 128 + i) * 128 + j] = c;
        sum += c * sq[i];
    }
    out[h * 128 + j] = b(sum);
}

// Four-warp 128-thread M=1 DeltaNet step across (32, 4, 1) CTAs (32 rows/warp -> 4x MLP & lower registers).
// Grid = (32, 4, 1), Block = (128, 1, 1).
__device__ __forceinline__ void delta_step_one_fast_impl(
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
        float s = state[(h * 128 + row_base + r) * 128 + j];
        column[r] = __fmul_rn(s, decay);
        mem_part += column[r] * sk[row_base + r];
    }
    s_mem[warp_id][lane] = mem_part;
    __syncthreads();

    float mem = (s_mem[0][lane] + s_mem[1][lane]) + (s_mem[2][lane] + s_mem[3][lane]);
    float delta = (f(qkv[4096 + h * 128 + j]) - mem) * rate;
    float sum_part = 0.f;
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        float c = delta_state_update(column[r], sk[row_base + r], delta);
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

extern "C" __global__ void delta_step_one_fast(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ beta,
    const B* __restrict__ log_a, const B* __restrict__ bias,
    float* __restrict__ state, B* __restrict__ out
) {
    delta_step_one_fast_impl(qkv, a, beta, log_a, bias, state, out);
}

// Grid = (32, 4 * rows, 1), Block = (128, 1, 1). Four rows of blocks per group.
extern "C" __global__ void delta_step_rows(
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
        delta_step_one_fast_impl(qkv + t * 8192, a + t * 32, beta + t * 32, log_a, bias,
                                 (float*)state[16 + g], out + t * 4096);
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3])
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr
) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr
) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, const void* smem_ptr
) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void cp_async_ca_16_or_zero(
    void* smem_ptr, const void* glob_ptr, int src_size
) {
    unsigned int smem_addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(glob_ptr), "r"(src_size)
    );
}

#endif

// Pure IEEE FP32 Chunk-64 WY Phase 1: transposed LDS.128 QK^T/KK^T + 2-pass blocked FP32 solve_triangular (`2` CTAs/SM).
// Grid = (ceil(n / 64), 32, 1), Block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void delta_wy_phase1_fp32(
    const B* __restrict__ qkv,
    const B* __restrict__ a,
    const B* __restrict__ beta,
    const B* __restrict__ log_a,
    const B* __restrict__ bias,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ new_values,
    float* __restrict__ k_cumdecay,
    float* __restrict__ intra,
    float* __restrict__ exp_cum_out,
    float* __restrict__ end_scale_out,
    float* __restrict__ chunk_decay,
    int n,
    int v_stride
) {
    __shared__ __align__(16) unsigned char s_raw[41984];
    __shared__ float s_cum[64];
    __shared__ float s_exp_cum[64];
    __shared__ float s_rate[64];

    int c = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int num_chunks = (int)gridDim.x;
    int t0 = c * 64;
    int tile = min(64, n - t0);
    int kh_base = (h >> 1) * 128;

    if (tid < 64) {
        float g_val = 0.f;
        float r_val = 0.f;
        if (tid < tile) {
            size_t sp = (size_t)(t0 + tid) * 32 + h;
            float z = f(a[sp]) + f(bias[h]);
            float sp_dt = z > 20.f ? z : log1pf(expf(z));
            g_val = -expf(f(log_a[h])) * sp_dt;
            r_val = f(b(sigmoid(f(beta[sp]))));
        }
        s_cum[tid] = g_val;
        s_rate[tid] = r_val;
    }
    __syncthreads();

    if (tid == 0) {
        float csum = 0.f;
        for (int i = 0; i < 64; ++i) {
            csum += s_cum[i];
            s_cum[i] = csum;
        }
        chunk_decay[h * num_chunks + c] = expf(csum);
    }
    __syncthreads();

    if (tid < 64) {
        float ec = expf(s_cum[tid]);
        s_exp_cum[tid] = ec;
        size_t hc_64 = ((size_t)h * num_chunks + c) * 64;
        exp_cum_out[hc_64 + tid] = (tid < tile) ? ec : 0.f;
        end_scale_out[hc_64 + tid] = (tid < tile) ? expf(s_cum[63] - s_cum[tid]) : 0.f;
    }
    __syncthreads();

    float (*s_qt)[68] = (float (*)[68])s_raw;
    float (*s_kt)[68] = (float (*)[68])(s_raw + 17408);
    int tm = tid >> 4;
    int tn = tid & 15;
    int m0 = tm * 4;
    int n0 = tn * 4;

    float qk[4][4] = {};
    float kk[4][4] = {};

    for (int half = 0; half < 2; ++half) {
        int d_off = half * 64;
        if (tile == 64) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx4 = tid + it * 256;
                int dt = idx4 >> 4;
                int dc4 = (idx4 & 15) * 4;
                size_t kp = (size_t)(t0 + dt) * 2048 + kh_base + d_off + dc4;
                float4 qv = *(const float4*)(&q_norm[kp]);
                float4 kv = *(const float4*)(&k_norm[kp]);
                s_qt[dc4 + 0][dt] = qv.x;
                s_qt[dc4 + 1][dt] = qv.y;
                s_qt[dc4 + 2][dt] = qv.z;
                s_qt[dc4 + 3][dt] = qv.w;
                s_kt[dc4 + 0][dt] = kv.x;
                s_kt[dc4 + 1][dt] = kv.y;
                s_kt[dc4 + 2][dt] = kv.z;
                s_kt[dc4 + 3][dt] = kv.w;
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx4 = tid + it * 256;
                int dt = idx4 >> 4;
                int dc4 = (idx4 & 15) * 4;
                float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (dt < tile) {
                    size_t kp = (size_t)(t0 + dt) * 2048 + kh_base + d_off + dc4;
                    qv = *(const float4*)(&q_norm[kp]);
                    kv = *(const float4*)(&k_norm[kp]);
                }
                s_qt[dc4 + 0][dt] = qv.x;
                s_qt[dc4 + 1][dt] = qv.y;
                s_qt[dc4 + 2][dt] = qv.z;
                s_qt[dc4 + 3][dt] = qv.w;
                s_kt[dc4 + 0][dt] = kv.x;
                s_kt[dc4 + 1][dt] = kv.y;
                s_kt[dc4 + 2][dt] = kv.z;
                s_kt[dc4 + 3][dt] = kv.w;
            }
        }
        __syncthreads();

        #pragma unroll 8
        for (int d = 0; d < 64; ++d) {
            float4 qa = *(const float4*)(&s_qt[d][m0]);
            float4 ka = *(const float4*)(&s_kt[d][m0]);
            float4 kb = *(const float4*)(&s_kt[d][n0]);
            qk[0][0] += qa.x * kb.x; qk[0][1] += qa.x * kb.y; qk[0][2] += qa.x * kb.z; qk[0][3] += qa.x * kb.w;
            qk[1][0] += qa.y * kb.x; qk[1][1] += qa.y * kb.y; qk[1][2] += qa.y * kb.z; qk[1][3] += qa.y * kb.w;
            qk[2][0] += qa.z * kb.x; qk[2][1] += qa.z * kb.y; qk[2][2] += qa.z * kb.z; qk[2][3] += qa.z * kb.w;
            qk[3][0] += qa.w * kb.x; qk[3][1] += qa.w * kb.y; qk[3][2] += qa.w * kb.z; qk[3][3] += qa.w * kb.w;
            kk[0][0] += ka.x * kb.x; kk[0][1] += ka.x * kb.y; kk[0][2] += ka.x * kb.z; kk[0][3] += ka.x * kb.w;
            kk[1][0] += ka.y * kb.x; kk[1][1] += ka.y * kb.y; kk[1][2] += ka.y * kb.z; kk[1][3] += ka.y * kb.w;
            kk[2][0] += ka.z * kb.x; kk[2][1] += ka.z * kb.y; kk[2][2] += ka.z * kb.z; kk[2][3] += ka.z * kb.w;
            kk[3][0] += ka.w * kb.x; kk[3][1] += ka.w * kb.y; kk[3][2] += ka.w * kb.z; kk[3][3] += ka.w * kb.w;
        }
        __syncthreads();
    }

    float* s_ut = (float*)s_raw;
    float (*s_vec)[132] = (float (*)[132])(s_raw + 8192);
    size_t hc_mat_base = ((size_t)h * num_chunks + c) * (64 * 64);

    if (tile == 64) {
        if (tm > tn) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r = m0 + mi;
                int ut_base = (r * (r - 1)) >> 1;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int col = n0 + ni;
                    float dec = expf(s_cum[r] - s_cum[col]);
                    intra[hc_mat_base + r * 64 + col] = qk[mi][ni] * dec;
                    s_ut[ut_base + col] = kk[mi][ni] * s_rate[r] * dec;
                }
            }
        } else if (tm < tn) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r = m0 + mi;
                *(float4*)(&intra[hc_mat_base + r * 64 + n0]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r = m0 + mi;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int col = n0 + ni;
                    if (r >= col) {
                        float dec = expf(s_cum[r] - s_cum[col]);
                        intra[hc_mat_base + r * 64 + col] = qk[mi][ni] * dec;
                        if (r > col) {
                            s_ut[((r * (r - 1)) >> 1) + col] = kk[mi][ni] * s_rate[r] * dec;
                        }
                    } else {
                        intra[hc_mat_base + r * 64 + col] = 0.f;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r = m0 + mi;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int col = n0 + ni;
                if (r < tile && col < tile && r >= col) {
                    float dec = expf(s_cum[r] - s_cum[col]);
                    intra[hc_mat_base + r * 64 + col] = qk[mi][ni] * dec;
                    if (r > col) {
                        s_ut[((r * (r - 1)) >> 1) + col] = kk[mi][ni] * s_rate[r] * dec;
                    }
                } else {
                    intra[hc_mat_base + r * 64 + col] = 0.f;
                }
            }
        }
    }
    __syncthreads();

    // 2-pass 128-col blocked pure-FP32 solve_triangular(I + L, RHS).
    size_t hc_vec_base = ((size_t)h * num_chunks + c) * (64 * 128);
    int v_off = (v_stride == 8192) ? 4096 : 0;
    int dr = tid >> 4;
    int dc8 = (tid & 15) * 8;
    for (int pass = 0; pass < 2; ++pass) {
        float* dst_ptr = ((pass == 0) ? new_values : k_cumdecay) + hc_vec_base;
        if (tile == 64) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 256;
                int dt = idx4 >> 5;
                int dc4 = (idx4 & 31) * 4;
                float4 rhs;
                if (pass == 0) {
                    uint2 uv = *(const uint2*)(&qkv[(size_t)(t0 + dt) * v_stride + v_off + h * 128 + dc4]);
                    float sc = s_rate[dt];
                    rhs = make_float4(
                        f((B)(uv.x & 0xFFFFu)) * sc,
                        f((B)(uv.x >> 16)) * sc,
                        f((B)(uv.y & 0xFFFFu)) * sc,
                        f((B)(uv.y >> 16)) * sc
                    );
                } else {
                    float4 kv = *(const float4*)(&k_norm[(size_t)(t0 + dt) * 2048 + kh_base + dc4]);
                    float sc = s_rate[dt] * s_exp_cum[dt];
                    rhs = make_float4(kv.x * sc, kv.y * sc, kv.z * sc, kv.w * sc);
                }
                *(float4*)(&s_vec[dt][dc4]) = rhs;
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 256;
                int dt = idx4 >> 5;
                int dc4 = (idx4 & 31) * 4;
                float4 rhs = make_float4(0.f, 0.f, 0.f, 0.f);
                if (dt < tile) {
                    if (pass == 0) {
                        uint2 uv = *(const uint2*)(&qkv[(size_t)(t0 + dt) * v_stride + v_off + h * 128 + dc4]);
                        float sc = s_rate[dt];
                        rhs = make_float4(
                            f((B)(uv.x & 0xFFFFu)) * sc,
                            f((B)(uv.x >> 16)) * sc,
                            f((B)(uv.y & 0xFFFFu)) * sc,
                            f((B)(uv.y >> 16)) * sc
                        );
                    } else {
                        float4 kv = *(const float4*)(&k_norm[(size_t)(t0 + dt) * 2048 + kh_base + dc4]);
                        float sc = s_rate[dt] * s_exp_cum[dt];
                        rhs = make_float4(kv.x * sc, kv.y * sc, kv.z * sc, kv.w * sc);
                    }
                }
                *(float4*)(&s_vec[dt][dc4]) = rhs;
            }
        }
        __syncthreads();

        for (int blk = 0; blk < 4; ++blk) {
            int r0 = blk * 16;
            if (r0 < tile) {
                if (blk > 0) {
                    int row = r0 + dr;
                    if (row < tile) {
                        int ut_base = (row * (row - 1)) >> 1;
                        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                        float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
                        #pragma unroll 8
                        for (int k = 0; k < r0; ++k) {
                            float lv = s_ut[ut_base + k];
                            float4 v0 = *(const float4*)(&s_vec[k][dc8]);
                            float4 v1 = *(const float4*)(&s_vec[k][dc8 + 4]);
                            a0 += lv * v0.x; a1 += lv * v0.y; a2 += lv * v0.z; a3 += lv * v0.w;
                            a4 += lv * v1.x; a5 += lv * v1.y; a6 += lv * v1.z; a7 += lv * v1.w;
                        }
                        float4 r0v = *(const float4*)(&s_vec[row][dc8]);
                        float4 r1v = *(const float4*)(&s_vec[row][dc8 + 4]);
                        *(float4*)(&s_vec[row][dc8]) = make_float4(r0v.x - a0, r0v.y - a1, r0v.z - a2, r0v.w - a3);
                        *(float4*)(&s_vec[row][dc8 + 4]) = make_float4(r1v.x - a4, r1v.y - a5, r1v.z - a6, r1v.w - a7);
                    }
                    __syncthreads();
                }
                if (tid < 128) {
                    int i_lim = min(16, tile - r0);
                    float x_col[16];
                    x_col[0] = s_vec[r0][tid];
                    if (i_lim == 16) {
                        #pragma unroll
                        for (int i = 1; i < 16; ++i) {
                            int ut_base = ((r0 + i) * (r0 + i - 1)) >> 1;
                            float acc = 0.f;
                            #pragma unroll
                            for (int j = 0; j < i; ++j) {
                                acc += s_ut[ut_base + r0 + j] * x_col[j];
                            }
                            x_col[i] = s_vec[r0 + i][tid] - acc;
                            s_vec[r0 + i][tid] = x_col[i];
                        }
                    } else {
                        for (int i = 1; i < i_lim; ++i) {
                            int ut_base = ((r0 + i) * (r0 + i - 1)) >> 1;
                            float acc = 0.f;
                            for (int j = 0; j < i; ++j) {
                                acc += s_ut[ut_base + r0 + j] * x_col[j];
                            }
                            x_col[i] = s_vec[r0 + i][tid] - acc;
                            s_vec[r0 + i][tid] = x_col[i];
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tile == 64) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 256;
                int dt = idx4 >> 5;
                int dc4 = (idx4 & 31) * 4;
                *(float4*)(&dst_ptr[(size_t)dt * 128 + dc4]) = *(const float4*)(&s_vec[dt][dc4]);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 256;
                int dt = idx4 >> 5;
                int dc4 = (idx4 & 31) * 4;
                float4 out_v = (dt < tile)
                    ? *(const float4*)(&s_vec[dt][dc4])
                    : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)(&dst_ptr[(size_t)dt * 128 + dc4]) = out_v;
            }
        }
        __syncthreads();
    }
}

// Single-wave 2-CTA/SM pure IEEE FP32 Chunk-64 WY Phase 2 (`41.25 KiB` smem, 4x4 register tile + LDS.128).
// Contiguous `tm * 8 + q` K-row ownership enables vectorized float4 loads in Step (d).
// Grid = (32, 4, 1), Block = (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void delta_wy_phase2_fp32(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ new_values,
    const float* __restrict__ k_cumdecay,
    const float* __restrict__ intra,
    const float* __restrict__ exp_cum_in,
    const float* __restrict__ end_scale_in,
    const float* __restrict__ chunk_decay,
    float* __restrict__ state,
    B* __restrict__ out,
    int n,
    int num_chunks
) {
    __shared__ __align__(16) float s_state[128][32];
    __shared__ __align__(16) float s_buf[64][68];
    __shared__ __align__(16) float s_vn[64][32];
    __shared__ __align__(16) float s_sc[64];

    int h = (int)blockIdx.x;
    int vb = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int kh_base = (h >> 1) * 128;
    int j_base = vb * 32;
    int tm = tid >> 3;
    int tn = tid & 7;
    int r0 = tm * 4;
    int c0 = tn * 4;

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        *(float4*)(&s_state[tm * 8 + q][c0]) =
            *(const float4*)(&state[(size_t)(h * 128 + tm * 8 + q) * 128 + j_base + c0]);
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        int t0 = c * 64;
        int tile = min(64, n - t0);
        size_t hc_vec_base = ((size_t)h * num_chunks + c) * (64 * 128);
        size_t hc_mat_base = ((size_t)h * num_chunks + c) * (64 * 64);
        size_t hc_64 = ((size_t)h * num_chunks + c) * 64;

        if (tile == 64) {
            if (tid < 64) {
                s_sc[tid] = exp_cum_in[hc_64 + tid];
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int r = r0 + m;
                *(float4*)(&s_vn[r][c0]) =
                    *(const float4*)(&new_values[hc_vec_base + (size_t)r * 128 + j_base + c0]);
            }
        } else {
            if (tid < 64) {
                s_sc[tid] = (tid < tile) ? exp_cum_in[hc_64 + tid] : 0.f;
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int r = r0 + m;
                *(float4*)(&s_vn[r][c0]) = (r < tile)
                    ? *(const float4*)(&new_values[hc_vec_base + (size_t)r * 128 + j_base + c0])
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }

        // Fused (a) vn = k_cumdecay @ state and (b) out_acc = q_norm @ state using 4x4 register tiles + LDS.128.
        float vn[4][4] = {};
        float out_acc[4][4] = {};
        float (*s_kc)[68] = s_buf;
        float (*s_qd)[68] = s_buf + 32;
        if (tile == 64) {
            for (int part = 0; part < 4; ++part) {
                int k_off = part * 32;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int idx4 = tid + it * 128;
                    int dt = idx4 >> 3;
                    int k4 = (idx4 & 7) * 4;
                    float4 kc4 = *(const float4*)(&k_cumdecay[hc_vec_base + (size_t)dt * 128 + k_off + k4]);
                    float4 qd4 = *(const float4*)(&q_norm[(size_t)(t0 + dt) * 2048 + kh_base + k_off + k4]);
                    s_kc[k4 + 0][dt] = kc4.x;
                    s_kc[k4 + 1][dt] = kc4.y;
                    s_kc[k4 + 2][dt] = kc4.z;
                    s_kc[k4 + 3][dt] = kc4.w;
                    s_qd[k4 + 0][dt] = qd4.x;
                    s_qd[k4 + 1][dt] = qd4.y;
                    s_qd[k4 + 2][dt] = qd4.z;
                    s_qd[k4 + 3][dt] = qd4.w;
                }
                __syncthreads();
                #pragma unroll 8
                for (int k = 0; k < 32; ++k) {
                    float4 k4 = *(const float4*)(&s_kc[k][r0]);
                    float4 q4 = *(const float4*)(&s_qd[k][r0]);
                    float4 stv = *(const float4*)(&s_state[k_off + k][c0]);
                    vn[0][0] += k4.x * stv.x; vn[0][1] += k4.x * stv.y; vn[0][2] += k4.x * stv.z; vn[0][3] += k4.x * stv.w;
                    vn[1][0] += k4.y * stv.x; vn[1][1] += k4.y * stv.y; vn[1][2] += k4.y * stv.z; vn[1][3] += k4.y * stv.w;
                    vn[2][0] += k4.z * stv.x; vn[2][1] += k4.z * stv.y; vn[2][2] += k4.z * stv.z; vn[2][3] += k4.z * stv.w;
                    vn[3][0] += k4.w * stv.x; vn[3][1] += k4.w * stv.y; vn[3][2] += k4.w * stv.z; vn[3][3] += k4.w * stv.w;
                    out_acc[0][0] += q4.x * stv.x; out_acc[0][1] += q4.x * stv.y; out_acc[0][2] += q4.x * stv.z; out_acc[0][3] += q4.x * stv.w;
                    out_acc[1][0] += q4.y * stv.x; out_acc[1][1] += q4.y * stv.y; out_acc[1][2] += q4.y * stv.z; out_acc[1][3] += q4.y * stv.w;
                    out_acc[2][0] += q4.z * stv.x; out_acc[2][1] += q4.z * stv.y; out_acc[2][2] += q4.z * stv.z; out_acc[2][3] += q4.z * stv.w;
                    out_acc[3][0] += q4.w * stv.x; out_acc[3][1] += q4.w * stv.y; out_acc[3][2] += q4.w * stv.z; out_acc[3][3] += q4.w * stv.w;
                }
                __syncthreads();
            }

            // Finalize s_vn = new_values - vn, scale out by exp_cum_in, and transpose intra into s_buf.
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int r = r0 + m;
                float4 nv = *(const float4*)(&s_vn[r][c0]);
                *(float4*)(&s_vn[r][c0]) =
                    make_float4(nv.x - vn[m][0], nv.y - vn[m][1], nv.z - vn[m][2], nv.w - vn[m][3]);
                float ec = s_sc[r];
                #pragma unroll
                for (int col = 0; col < 4; ++col) {
                    out_acc[m][col] *= ec;
                }
            }
            float (*s_it)[68] = s_buf;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 128;
                int dt = idx4 >> 4;
                int k4 = (idx4 & 15) * 4;
                float4 iv = *(const float4*)(&intra[hc_mat_base + (size_t)dt * 64 + k4]);
                s_it[k4 + 0][dt] = iv.x;
                s_it[k4 + 1][dt] = iv.y;
                s_it[k4 + 2][dt] = iv.z;
                s_it[k4 + 3][dt] = iv.w;
            }
            __syncthreads();
            if (tid < 64) {
                s_sc[tid] = end_scale_in[hc_64 + tid];
            }

            // (c) intra_acc = intra @ v_new -> BF16 out (full tile == 64 unrolled).
            float intra_acc[4][4] = {};
            int n_blk16 = (tid >> 5) + 1;
            for (int b16 = 0; b16 < n_blk16; ++b16) {
                int k_base = b16 * 16;
                #pragma unroll
                for (int dk = 0; dk < 16; ++dk) {
                    float4 i4 = *(const float4*)(&s_it[k_base + dk][r0]);
                    float4 bv = *(const float4*)(&s_vn[k_base + dk][c0]);
                    intra_acc[0][0] += i4.x * bv.x; intra_acc[0][1] += i4.x * bv.y; intra_acc[0][2] += i4.x * bv.z; intra_acc[0][3] += i4.x * bv.w;
                    intra_acc[1][0] += i4.y * bv.x; intra_acc[1][1] += i4.y * bv.y; intra_acc[1][2] += i4.y * bv.z; intra_acc[1][3] += i4.y * bv.w;
                    intra_acc[2][0] += i4.z * bv.x; intra_acc[2][1] += i4.z * bv.y; intra_acc[2][2] += i4.z * bv.z; intra_acc[2][3] += i4.z * bv.w;
                    intra_acc[3][0] += i4.w * bv.x; intra_acc[3][1] += i4.w * bv.y; intra_acc[3][2] += i4.w * bv.z; intra_acc[3][3] += i4.w * bv.w;
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int r = r0 + m;
                B y0 = b(out_acc[m][0] + intra_acc[m][0]);
                B y1 = b(out_acc[m][1] + intra_acc[m][1]);
                B y2 = b(out_acc[m][2] + intra_acc[m][2]);
                B y3 = b(out_acc[m][3] + intra_acc[m][3]);
                *(uint2*)(&out[(size_t)(t0 + r) * 4096 + h * 128 + j_base + c0]) = make_uint2(
                    (unsigned int)y0 | ((unsigned int)y1 << 16),
                    (unsigned int)y2 | ((unsigned int)y3 << 16)
                );
            }
        } else {
            for (int part = 0; part < 4; ++part) {
                int k_off = part * 32;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int idx4 = tid + it * 128;
                    int dt = idx4 >> 3;
                    int k4 = (idx4 & 7) * 4;
                    float4 kc4 = make_float4(0.f, 0.f, 0.f, 0.f);
                    float4 qd4 = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (dt < tile) {
                        kc4 = *(const float4*)(&k_cumdecay[hc_vec_base + (size_t)dt * 128 + k_off + k4]);
                        qd4 = *(const float4*)(&q_norm[(size_t)(t0 + dt) * 2048 + kh_base + k_off + k4]);
                    }
                    s_kc[k4 + 0][dt] = kc4.x;
                    s_kc[k4 + 1][dt] = kc4.y;
                    s_kc[k4 + 2][dt] = kc4.z;
                    s_kc[k4 + 3][dt] = kc4.w;
                    s_qd[k4 + 0][dt] = qd4.x;
                    s_qd[k4 + 1][dt] = qd4.y;
                    s_qd[k4 + 2][dt] = qd4.z;
                    s_qd[k4 + 3][dt] = qd4.w;
                }
                __syncthreads();
                #pragma unroll 8
                for (int k = 0; k < 32; ++k) {
                    float4 k4 = *(const float4*)(&s_kc[k][r0]);
                    float4 q4 = *(const float4*)(&s_qd[k][r0]);
                    float4 stv = *(const float4*)(&s_state[k_off + k][c0]);
                    vn[0][0] += k4.x * stv.x; vn[0][1] += k4.x * stv.y; vn[0][2] += k4.x * stv.z; vn[0][3] += k4.x * stv.w;
                    vn[1][0] += k4.y * stv.x; vn[1][1] += k4.y * stv.y; vn[1][2] += k4.y * stv.z; vn[1][3] += k4.y * stv.w;
                    vn[2][0] += k4.z * stv.x; vn[2][1] += k4.z * stv.y; vn[2][2] += k4.z * stv.z; vn[2][3] += k4.z * stv.w;
                    vn[3][0] += k4.w * stv.x; vn[3][1] += k4.w * stv.y; vn[3][2] += k4.w * stv.z; vn[3][3] += k4.w * stv.w;
                    out_acc[0][0] += q4.x * stv.x; out_acc[0][1] += q4.x * stv.y; out_acc[0][2] += q4.x * stv.z; out_acc[0][3] += q4.x * stv.w;
                    out_acc[1][0] += q4.y * stv.x; out_acc[1][1] += q4.y * stv.y; out_acc[1][2] += q4.y * stv.z; out_acc[1][3] += q4.y * stv.w;
                    out_acc[2][0] += q4.z * stv.x; out_acc[2][1] += q4.z * stv.y; out_acc[2][2] += q4.z * stv.z; out_acc[2][3] += q4.z * stv.w;
                    out_acc[3][0] += q4.w * stv.x; out_acc[3][1] += q4.w * stv.y; out_acc[3][2] += q4.w * stv.z; out_acc[3][3] += q4.w * stv.w;
                }
                __syncthreads();
            }

            // Finalize s_vn = new_values - vn, scale out by exp_cum_in, and transpose intra into s_buf.
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int r = r0 + m;
                float4 nv = *(const float4*)(&s_vn[r][c0]);
                *(float4*)(&s_vn[r][c0]) = (r < tile)
                    ? make_float4(nv.x - vn[m][0], nv.y - vn[m][1], nv.z - vn[m][2], nv.w - vn[m][3])
                    : make_float4(0.f, 0.f, 0.f, 0.f);
                float ec = s_sc[r];
                #pragma unroll
                for (int col = 0; col < 4; ++col) {
                    out_acc[m][col] *= ec;
                }
            }
            float (*s_it)[68] = s_buf;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 128;
                int dt = idx4 >> 4;
                int k4 = (idx4 & 15) * 4;
                float4 iv = *(const float4*)(&intra[hc_mat_base + (size_t)dt * 64 + k4]);
                s_it[k4 + 0][dt] = iv.x;
                s_it[k4 + 1][dt] = iv.y;
                s_it[k4 + 2][dt] = iv.z;
                s_it[k4 + 3][dt] = iv.w;
            }
            __syncthreads();
            if (tid < 64) {
                s_sc[tid] = (tid < tile) ? end_scale_in[hc_64 + tid] : 0.f;
            }

            // (c) intra_acc = intra @ v_new -> BF16 out.
            float intra_acc[4][4] = {};
            int k_lim = min(tile, ((tid >> 5) + 1) * 16);
            #pragma unroll 8
            for (int k = 0; k < k_lim; ++k) {
                float4 i4 = *(const float4*)(&s_it[k][r0]);
                float4 bv = *(const float4*)(&s_vn[k][c0]);
                intra_acc[0][0] += i4.x * bv.x; intra_acc[0][1] += i4.x * bv.y; intra_acc[0][2] += i4.x * bv.z; intra_acc[0][3] += i4.x * bv.w;
                intra_acc[1][0] += i4.y * bv.x; intra_acc[1][1] += i4.y * bv.y; intra_acc[1][2] += i4.y * bv.z; intra_acc[1][3] += i4.y * bv.w;
                intra_acc[2][0] += i4.z * bv.x; intra_acc[2][1] += i4.z * bv.y; intra_acc[2][2] += i4.z * bv.z; intra_acc[2][3] += i4.z * bv.w;
                intra_acc[3][0] += i4.w * bv.x; intra_acc[3][1] += i4.w * bv.y; intra_acc[3][2] += i4.w * bv.z; intra_acc[3][3] += i4.w * bv.w;
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int r = r0 + m;
                if (t0 + r < n) {
                    B y0 = b(out_acc[m][0] + intra_acc[m][0]);
                    B y1 = b(out_acc[m][1] + intra_acc[m][1]);
                    B y2 = b(out_acc[m][2] + intra_acc[m][2]);
                    B y3 = b(out_acc[m][3] + intra_acc[m][3]);
                    *(uint2*)(&out[(size_t)(t0 + r) * 4096 + h * 128 + j_base + c0]) = make_uint2(
                        (unsigned int)y0 | ((unsigned int)y1 << 16),
                        (unsigned int)y2 | ((unsigned int)y3 << 16)
                    );
                }
            }
        }
        __syncthreads();

        // (d) st = cdec * st + k_norm^T @ (end_scale * v_new) with contiguous LDS.128 loads.
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int r = r0 + m;
            float es = s_sc[r];
            float4 v = *(const float4*)(&s_vn[r][c0]);
            *(float4*)(&s_vn[r][c0]) = make_float4(v.x * es, v.y * es, v.z * es, v.w * es);
        }
        float cdec = chunk_decay[h * num_chunks + c];
        float st[8][4];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            float4 sv = *(const float4*)(&s_state[tm * 8 + q][c0]);
            st[q][0] = sv.x * cdec;
            st[q][1] = sv.y * cdec;
            st[q][2] = sv.z * cdec;
            st[q][3] = sv.w * cdec;
        }
        float (*s_ke)[132] = (float (*)[132])s_buf;
        if (tile == 64) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 128;
                int d = idx4 >> 5;
                int kr4 = (idx4 & 31) * 4;
                *(float4*)(&s_ke[d][kr4]) =
                    *(const float4*)(&k_norm[(size_t)(t0 + d) * 2048 + kh_base + kr4]);
            }
            __syncthreads();
            #pragma unroll 8
            for (int d = 0; d < 32; ++d) {
                float4 vv = *(const float4*)(&s_vn[d][c0]);
                float4 kv0 = *(const float4*)(&s_ke[d][tm * 8]);
                float4 kv1 = *(const float4*)(&s_ke[d][tm * 8 + 4]);
                float kvs[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    st[q][0] += kvs[q] * vv.x;
                    st[q][1] += kvs[q] * vv.y;
                    st[q][2] += kvs[q] * vv.z;
                    st[q][3] += kvs[q] * vv.w;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx4 = tid + it * 128;
                int d = idx4 >> 5;
                int kr4 = (idx4 & 31) * 4;
                *(float4*)(&s_ke[d][kr4]) =
                    *(const float4*)(&k_norm[(size_t)(t0 + 32 + d) * 2048 + kh_base + kr4]);
            }
            __syncthreads();
            #pragma unroll 8
            for (int d = 0; d < 32; ++d) {
                float4 vv = *(const float4*)(&s_vn[32 + d][c0]);
                float4 kv0 = *(const float4*)(&s_ke[d][tm * 8]);
                float4 kv1 = *(const float4*)(&s_ke[d][tm * 8 + 4]);
                float kvs[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    st[q][0] += kvs[q] * vv.x;
                    st[q][1] += kvs[q] * vv.y;
                    st[q][2] += kvs[q] * vv.z;
                    st[q][3] += kvs[q] * vv.w;
                }
            }
        } else {
            {
                int d_lim0 = min(32, tile);
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int idx4 = tid + it * 128;
                    int d = idx4 >> 5;
                    int kr4 = (idx4 & 31) * 4;
                    *(float4*)(&s_ke[d][kr4]) = (d < d_lim0)
                        ? *(const float4*)(&k_norm[(size_t)(t0 + d) * 2048 + kh_base + kr4])
                        : make_float4(0.f, 0.f, 0.f, 0.f);
                }
                __syncthreads();
                #pragma unroll 8
                for (int d = 0; d < d_lim0; ++d) {
                    float4 vv = *(const float4*)(&s_vn[d][c0]);
                    float4 kv0 = *(const float4*)(&s_ke[d][tm * 8]);
                    float4 kv1 = *(const float4*)(&s_ke[d][tm * 8 + 4]);
                    float kvs[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        st[q][0] += kvs[q] * vv.x;
                        st[q][1] += kvs[q] * vv.y;
                        st[q][2] += kvs[q] * vv.z;
                        st[q][3] += kvs[q] * vv.w;
                    }
                }
            }
            if (32 < tile) {
                __syncthreads();
                int d_lim1 = tile - 32;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int idx4 = tid + it * 128;
                    int d = idx4 >> 5;
                    int kr4 = (idx4 & 31) * 4;
                    *(float4*)(&s_ke[d][kr4]) = (d < d_lim1)
                        ? *(const float4*)(&k_norm[(size_t)(t0 + 32 + d) * 2048 + kh_base + kr4])
                        : make_float4(0.f, 0.f, 0.f, 0.f);
                }
                __syncthreads();
                #pragma unroll 8
                for (int d = 0; d < d_lim1; ++d) {
                    float4 vv = *(const float4*)(&s_vn[32 + d][c0]);
                    float4 kv0 = *(const float4*)(&s_ke[d][tm * 8]);
                    float4 kv1 = *(const float4*)(&s_ke[d][tm * 8 + 4]);
                    float kvs[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        st[q][0] += kvs[q] * vv.x;
                        st[q][1] += kvs[q] * vv.y;
                        st[q][2] += kvs[q] * vv.z;
                        st[q][3] += kvs[q] * vv.w;
                    }
                }
            }
        }

        if (c + 1 < num_chunks) {
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                *(float4*)(&s_state[tm * 8 + q][c0]) =
                    make_float4(st[q][0], st[q][1], st[q][2], st[q][3]);
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                *(float4*)(&state[(size_t)(h * 128 + tm * 8 + q) * 128 + j_base + c0]) =
                    make_float4(st[q][0], st[q][1], st[q][2], st[q][3]);
            }
        }
    }
}

// One block per value head. Each lane owns one column of the F32 state.
// A pair of consecutive value heads uses the same query and key head.
extern "C" __global__ void delta_scan(const B* qkv, const B* a, const B* beta,
    const B* log_a, const B* bias, float* state, B* out, int n) {
    int h=blockIdx.x, j=threadIdx.x;
    __shared__ float q[128], k[128], qs[128], ks[128];
    float column[128];
    #pragma unroll
    for(int i=0;i<128;i++) column[i]=state[(h*128+i)*128+j];
    for(int t=0;t<n;t++) {
        int p=t*8192+(h/2)*128+j;
        float x=f(qkv[p]), y=f(qkv[p+2048]);
        qs[j]=x*x; ks[j]=y*y;
        __syncthreads();
        for(int stride=64;stride;stride/=2) {
            if(j<stride) {qs[j]+=qs[j+stride];ks[j]+=ks[j+stride];}
            __syncthreads();
        }
        q[j]=x*rsqrtf(qs[0]+1e-6f)*rsqrtf(128.f);
        k[j]=y*rsqrtf(ks[0]+1e-6f);
        float z=f(a[t*32+h])+f(bias[h]);
        float dt=z>20.f?z:log1pf(expf(z));
        float decay=expf(-expf(f(log_a[h]))*dt);
        float rate=f(b(sigmoid(f(beta[t*32+h]))));
        __syncthreads();
        float mem=0;
        #pragma unroll
        for(int i=0;i<128;i++) {
            column[i]*=decay;
            mem+=column[i]*k[i];
        }
        float delta=(f(qkv[t*8192+4096+h*128+j])-mem)*rate;
        float sum=0;
        #pragma unroll
        for(int i=0;i<128;i++) {
            column[i]+=k[i]*delta;
            sum+=column[i]*q[i];
        }
        out[t*4096+h*128+j]=b(sum);
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<128;i++) state[(h*128+i)*128+j]=column[i];
}

extern "C" __global__ void split_queries(const B* qg, B* q, const B* index, B* iq) {
    int t=blockIdx.x, j=threadIdx.x;
    for(int h=0;h<16;h++) q[t*4096+h*256+j]=qg[t*8192+h*512+j];
    iq[t*512+j]=index[t*640+j];
    iq[t*512+256+j]=index[t*640+256+j];
}

__device__ B rotate(const B* src,int j,const B* cs,const B* sn) {
    if(j>=64) return src[j];
    float other=j<32 ? -f(src[j+32]) : f(src[j-32]);
    return b(f(b(f(src[j])*f(cs[j])))+f(b(other*f(sn[j]))));
}

// Pack raw index keys and the two rotary tables, carrying 0..3 unfinished slots.
extern "C" __global__ void pack_index(const B* index,const B* cos,const B* sin,
    const B* tail,B* packed,int rem) {
    int t=blockIdx.x, j=threadIdx.x;
    if(t<rem) packed[t*256+j]=tail[t*256+j];
    else {
        int i=t-rem;
        packed[t*256+j]=j<128 ? index[i*640+512+j] :
            (j<192 ? cos[i*64+j-128] : sin[i*64+j-192]);
    }
}

extern "C" __global__ void group_index(const B* packed,B* means,B* tail,int count) {
    int g=blockIdx.x,j=threadIdx.x;
    float sum=0;
    for(int i=0;i<4;i++) sum+=f(packed[g*1024+i*256+j]);
    means[g*128+j]=b(sum*0.25f);
    if(g==0) {
        for(int i=j;i<1024;i+=128)
            tail[i]=(i/256<count%4) ? packed[count/4*1024+i] : 0;
    }
}

extern "C" __global__ void index_rope(const B* means,const B* packed,B* compressed,int start) {
    int g=blockIdx.x, j=threadIdx.x;
    const B* pos=packed+g*1024+128;
    compressed[(start+g)*128+j]=rotate(means+g*128,j,pos,pos+64);
}

// Q, K, V and the index queries one by one. Not used by the model: it writes BF16 whatever the
// format, which is what the tests hold the other writers to.
extern "C" __global__ void qsa_rope(const B* q,const B* k,const B* v,const B* iq,
    const B* cos,const B* sin,B* rq,B* keys,B* values,B* riq,int past) {
    int t=blockIdx.x,j=threadIdx.x;
    const B *cs=cos+t*64, *sn=sin+t*64;
    for(int h=0;h<16;h++) {
        int at=t*4096+h*256;
        rq[at+j]=rotate(q+at,j,cs,sn);
    }
    for(int h=0;h<2;h++) {
        int at=t*512+h*256;
        keys[past*512+at+j]=rotate(k+at,j,cs,sn);
        values[past*512+at+j]=v[at+j];
    }
    if(j<128) for(int h=0;h<4;h++) {
        int at=t*512+h*128;
        riq[at+j]=rotate(iq+at,j,cs,sn);
    }
}

__device__ void qsa_prep_fused_impl(
    const B* __restrict__ qg, const B* __restrict__ key, const B* __restrict__ value,
    const B* __restrict__ index, const B* __restrict__ qn, const B* __restrict__ kn,
    const B* __restrict__ iqn, const B* __restrict__ cos_tab, const B* __restrict__ sin_tab,
    B* __restrict__ rq, B* __restrict__ keys, B* __restrict__ values, B* __restrict__ riq,
    int past, int n, int rope_base, float eps
) {
    int t = blockIdx.x, hk = blockIdx.y, tid = threadIdx.x;
    __shared__ float sums[64], s_scale;
    __shared__ B s_norm[256];
    const B* cs = cos_tab + (size_t)(rope_base + t) * 64;
    const B* sn = sin_tab + (size_t)(rope_base + t) * 64;

    if (hk < 16) {
        // Q head: group=256, rms_t=32.
        const B* src = qg + (size_t)t * 8192 + hk * 512;
        if (tid < 32) {
            float a[4] = {};
            for (int j = tid * 4; j < 256; j += 128) {
                #pragma unroll
                for (int v = 0; v < 4; v++) {
                    float fv = f(src[j + v]);
                    a[v] += fv * fv;
                }
            }
            sums[tid] = a[0] + a[1] + a[2] + a[3];
        }
        __syncthreads();
        if (tid < 16) sums[tid] += sums[tid + 16]; __syncthreads();
        if (tid < 8) sums[tid] += sums[tid + 8]; __syncthreads();
        if (tid < 4) sums[tid] += sums[tid + 4]; __syncthreads();
        if (tid < 2) sums[tid] += sums[tid + 2]; __syncthreads();
        if (tid == 0) {
            sums[0] += sums[1];
            s_scale = rsqrtf(__fadd_rn(sums[0] / 256.f, eps));
        }
        __syncthreads();
        float sc = s_scale;
        for (int i = tid; i < 256; i += 64) {
            s_norm[i] = b((f(src[i]) * sc) * (1.f + f(qn[i])));
        }
        __syncthreads();
        B* dst = rq + (size_t)t * 4096 + hk * 256;
        for (int i = tid; i < 256; i += 64) dst[i] = rotate(s_norm, i, cs, sn);
    } else if (hk < 18) {
        // K+V head: group=256, k_threads = (n < 8 ? 64 : 32).
        int kh = hk - 16;
        const B* k_src = key + (size_t)t * 512 + kh * 256;
        const B* v_src = value + (size_t)t * 512 + kh * 256;
        int rms_t = (n < 8) ? 64 : 32;
        if (tid < rms_t) {
            float a[4] = {};
            for (int j = tid * 4; j < 256; j += rms_t * 4) {
                #pragma unroll
                for (int v = 0; v < 4; v++) {
                    float fv = f(k_src[j + v]);
                    a[v] += fv * fv;
                }
            }
            sums[tid] = a[0] + a[1] + a[2] + a[3];
        }
        __syncthreads();
        if (rms_t == 64 && tid < 32) sums[tid] += sums[tid + 32]; __syncthreads();
        if (tid < 16) sums[tid] += sums[tid + 16]; __syncthreads();
        if (tid < 8) sums[tid] += sums[tid + 8]; __syncthreads();
        if (tid < 4) sums[tid] += sums[tid + 4]; __syncthreads();
        if (tid < 2) sums[tid] += sums[tid + 2]; __syncthreads();
        if (tid == 0) {
            sums[0] += sums[1];
            s_scale = rsqrtf(__fadd_rn(sums[0] / 256.f, eps));
        }
        __syncthreads();
        float sc = s_scale;
        for (int i = tid; i < 256; i += 64) {
            s_norm[i] = b((f(k_src[i]) * sc) * (1.f + f(kn[i])));
        }
        __syncthreads();
        // The first warp stores the keys and the second the values, eight neighbours a lane.
        int first = (tid & 31) * 8;
        unsigned int x[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int at = first + i * 2;
            unsigned int lo = tid < 32 ? rotate(s_norm, at, cs, sn) : v_src[at];
            unsigned int hi = tid < 32 ? rotate(s_norm, at + 1, cs, sn) : v_src[at + 1];
            x[i] = lo | (hi << 16);
        }
        Kv to = tid < 32 ? kv_keys(keys) : kv_values(keys, values);
        kv_put8(to, (size_t)(past + t) * 2 + kh, tid & 31, make_uint4(x[0], x[1], x[2], x[3]));
    } else {
        // IQ head: group=128, rms_t=32.
        int ih = hk - 18;
        const B* src = index + (size_t)t * 640 + ih * 128;
        if (tid < 32) {
            float fv[4];
            #pragma unroll
            for (int v = 0; v < 4; v++) fv[v] = f(src[tid * 4 + v]);
            sums[tid] = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
        }
        __syncthreads();
        if (tid < 16) sums[tid] += sums[tid + 16]; __syncthreads();
        if (tid < 8) sums[tid] += sums[tid + 8]; __syncthreads();
        if (tid < 4) sums[tid] += sums[tid + 4]; __syncthreads();
        if (tid < 2) sums[tid] += sums[tid + 2]; __syncthreads();
        if (tid == 0) {
            sums[0] += sums[1];
            s_scale = rsqrtf(__fadd_rn(sums[0] / 128.f, eps));
        }
        __syncthreads();
        float sc = s_scale;
        for (int i = tid; i < 128; i += 64) {
            s_norm[i] = b((f(src[i]) * sc) * (1.f + f(iqn[i])));
        }
        __syncthreads();
        B* dst = riq + (size_t)t * 512 + ih * 128;
        for (int i = tid; i < 128; i += 64) dst[i] = rotate(s_norm, i, cs, sn);
    }
}

// Fused split_queries + 3x rms_norm + qsa_rope. Bit-exact with separate kernels.
// Grid = (n, 22, 1), Block = (64, 1, 1).
extern "C" __global__ void qsa_prep_fused(
    const B* __restrict__ qg, const B* __restrict__ key, const B* __restrict__ value,
    const B* __restrict__ index, const B* __restrict__ qn, const B* __restrict__ kn,
    const B* __restrict__ iqn, const B* __restrict__ cos_tab, const B* __restrict__ sin_tab,
    B* __restrict__ rq, B* __restrict__ keys, B* __restrict__ values, B* __restrict__ riq,
    int past, int n, float eps
) {
    qsa_prep_fused_impl(qg, key, value, index, qn, kn, iqn, cos_tab, sin_tab, rq, keys, values, riq, past, n, 0, eps);
}

// As `qsa_prep_fused` with n = 1 for every row of a decode step.
// Grid = (rows, 22, 1), Block = (64, 1, 1).
extern "C" __global__ void qsa_prep_rows(
    const B* __restrict__ qg, const B* __restrict__ key, const B* __restrict__ value,
    const B* __restrict__ index, const B* __restrict__ qn, const B* __restrict__ kn,
    const B* __restrict__ iqn, const StepRows* __restrict__ d,
    const unsigned long long* __restrict__ state, B* __restrict__ rq, B* __restrict__ riq, float eps
) {
    int t = blockIdx.x, g = d->group[t];
    qsa_prep_fused_impl(qg, key, value, index, qn, kn, iqn, d->cos[0], d->sin[0], rq,
                        (B*)state[g], (B*)state[16 + g], riq, d->past[t] - t, 1, 0, eps);
}

// 8-warp barrier-free prefill variant (`n >= 8`, bit-exact with `qsa_prep_fused`, zero smem).
// Grid = (n, 3, 1), Block = (256, 1, 1).
extern "C" __global__ void qsa_prep_prefill(
    const B* __restrict__ qg, const B* __restrict__ key, const B* __restrict__ value,
    const B* __restrict__ index, const B* __restrict__ qn, const B* __restrict__ kn,
    const B* __restrict__ iqn, const B* __restrict__ cos_tab, const B* __restrict__ sin_tab,
    B* __restrict__ rq, B* __restrict__ keys, B* __restrict__ values, B* __restrict__ riq,
    int past, int n, float eps
) {
    (void)n;
    int t = (int)blockIdx.x;
    int hk = (int)blockIdx.y * 8 + ((int)threadIdx.x >> 5);
    if (hk >= 22) return;
    int lane = (int)threadIdx.x & 31;

    const B* cs = cos_tab + (size_t)t * 64;
    const B* sn = sin_tab + (size_t)t * 64;

    const B* src;
    const B* wn;
    B* dst;
    int grp_dim;
    if (hk < 16) {
        src = qg + (size_t)t * 8192 + hk * 512;
        wn = qn;
        dst = rq + (size_t)t * 4096 + hk * 256;
        grp_dim = 256;
    } else if (hk < 18) {
        int kh = hk - 16;
        src = key + (size_t)t * 512 + kh * 256;
        const B* v_src = value + (size_t)t * 512 + kh * 256;
        kv_put8(kv_values(keys, values), (size_t)(past + t) * 2 + kh, lane, *(const uint4*)&v_src[lane * 8]);
        wn = kn;
        dst = 0;
        grp_dim = 256;
    } else {
        int ih = hk - 18;
        src = index + (size_t)t * 640 + ih * 128;
        wn = iqn;
        dst = riq + (size_t)t * 512 + ih * 128;
        grp_dim = 128;
    }

    uint2 sv0 = *(const uint2*)(&src[lane * 4]);
    uint2 sv1 = (grp_dim == 256) ? *(const uint2*)(&src[128 + lane * 4]) : make_uint2(0u, 0u);
    float a[4] = {};
    {
        unsigned short xs0[4] = {
            (unsigned short)(sv0.x & 0xFFFFu),
            (unsigned short)(sv0.x >> 16),
            (unsigned short)(sv0.y & 0xFFFFu),
            (unsigned short)(sv0.y >> 16),
        };
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float fv = f(xs0[v]);
            a[v] += fv * fv;
        }
    }
    if (grp_dim == 256) {
        unsigned short xs1[4] = {
            (unsigned short)(sv1.x & 0xFFFFu),
            (unsigned short)(sv1.x >> 16),
            (unsigned short)(sv1.y & 0xFFFFu),
            (unsigned short)(sv1.y >> 16),
        };
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float fv = f(xs1[v]);
            a[v] += fv * fv;
        }
    }
    float s = a[0] + a[1] + a[2] + a[3];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    }
    float s0 = __shfl_sync(0xFFFFFFFFu, s, 0);
    float sc = rsqrtf(__fadd_rn(s0 / (float)grp_dim, eps));

    if (hk == 16 || hk == 17) {
        // Keys go down in eights. The first 64 of a head are rotated.
        uint4 x;
        if (lane < 8) {
            unsigned int y[8];
            #pragma unroll
            for (int v = 0; v < 8; v++) {
                int i = lane * 8 + v, o = i ^ 32;
                B n = b((f(src[i]) * sc) * (1.f + f(wn[i])));
                B other = b((f(src[o]) * sc) * (1.f + f(wn[o])));
                y[v] = b(f(b(f(n) * f(cs[i]))) + f(b((i < 32 ? -f(other) : f(other)) * f(sn[i]))));
            }
            x = make_uint4(y[0] | (y[1] << 16), y[2] | (y[3] << 16), y[4] | (y[5] << 16), y[6] | (y[7] << 16));
        } else {
            uint4 k = *(const uint4*)&src[lane * 8], g = *(const uint4*)&wn[lane * 8];
            uint2 none = make_uint2(0u, 0u);
            uint2 lo = qwen_rms_norm_pack4(make_uint2(k.x, k.y), make_uint2(g.x, g.y), none, sc, 0);
            uint2 hi = qwen_rms_norm_pack4(make_uint2(k.z, k.w), make_uint2(g.z, g.w), none, sc, 0);
            x = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
        kv_put8(kv_keys(keys), (size_t)(past + t) * 2 + hk - 16, lane, x);
        return;
    }

    B n0 = b((f(src[lane]) * sc) * (1.f + f(wn[lane])));
    B n1 = b((f(src[lane + 32]) * sc) * (1.f + f(wn[lane + 32])));
    dst[lane] = b(f(b(f(n0) * f(cs[lane]))) + f(b((-f(n1)) * f(sn[lane]))));
    dst[lane + 32] = b(f(b(f(n1) * f(cs[lane + 32]))) + f(b(f(n0) * f(sn[lane + 32]))));

    if (lane >= 16) {
        uint2 wv0 = *(const uint2*)(&wn[lane * 4]);
        *(uint2*)(&dst[lane * 4]) = qwen_rms_norm_pack4(sv0, wv0, make_uint2(0u, 0u), sc, 0);
    }
    if (grp_dim == 256) {
        uint2 wv1 = *(const uint2*)(&wn[128 + lane * 4]);
        *(uint2*)(&dst[128 + lane * 4]) = qwen_rms_norm_pack4(sv1, wv1, make_uint2(0u, 0u), sc, 0);
    }
}

__device__ void qsa_index_fused_impl(
    const B* __restrict__ index, const B* __restrict__ cos_at, const B* __restrict__ sin_at,
    const B* __restrict__ ikn, B* __restrict__ tail, B* __restrict__ compressed,
    int past, float eps
) {
    int j = threadIdx.x;
    int rem = past % 4, count = rem + 1, start = past / 4;
    __shared__ B s_pack[4][256], s_mean[128];
    __shared__ float sums[32], s_scale;
    for (int t = 0; t < 4; t++) {
        if (t < rem) {
            s_pack[t][j] = tail[t * 256 + j];
            s_pack[t][128 + j] = tail[t * 256 + 128 + j];
        } else if (t == rem) {
            s_pack[t][j] = index[512 + j];
            s_pack[t][128 + j] = (j < 64) ? cos_at[j] : sin_at[j - 64];
        } else {
            s_pack[t][j] = 0;
            s_pack[t][128 + j] = 0;
        }
    }
    __syncthreads();
    float sum = f(s_pack[0][j]) + f(s_pack[1][j]) + f(s_pack[2][j]) + f(s_pack[3][j]);
    s_mean[j] = b(sum * 0.25f);
    for (int t = 0; t < 4; t++) {
        bool keep = (t < count % 4);
        tail[t * 256 + j] = keep ? s_pack[t][j] : 0;
        tail[t * 256 + 128 + j] = keep ? s_pack[t][128 + j] : 0;
    }
    __syncthreads();
    if (j < 32) {
        float fv[4];
        #pragma unroll
        for (int v = 0; v < 4; v++) fv[v] = f(s_mean[j * 4 + v]);
        sums[j] = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
    }
    __syncthreads();
    if (j < 16) sums[j] += sums[j + 16]; __syncthreads();
    if (j < 8) sums[j] += sums[j + 8]; __syncthreads();
    if (j < 4) sums[j] += sums[j + 4]; __syncthreads();
    if (j < 2) sums[j] += sums[j + 2]; __syncthreads();
    if (j == 0) {
        sums[0] += sums[1];
        s_scale = rsqrtf(__fadd_rn(sums[0] / 128.f, eps));
    }
    __syncthreads();
    B normed = b((f(s_mean[j]) * s_scale) * (1.f + f(ikn[j])));
    __syncthreads();
    s_mean[j] = normed;
    __syncthreads();
    compressed[(size_t)start * 128 + j] = rotate(s_mean, j, &s_pack[0][128], &s_pack[0][192]);
}

// Single-CTA fused pack_index + group_index + rms_norm + index_rope for n=1 decode.
// Grid = (1, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void qsa_index_fused(
    const B* __restrict__ index, const B* __restrict__ cos_tab, const B* __restrict__ sin_tab,
    const B* __restrict__ ikn, B* __restrict__ tail, B* __restrict__ compressed,
    int past, float eps
) {
    qsa_index_fused_impl(index, cos_tab, sin_tab, ikn, tail, compressed, past, eps);
}

// As `qsa_index_fused` for every row of a decode step. Grid = (rows, 1, 1), one block per group.
extern "C" __global__ void qsa_index_rows(
    const B* __restrict__ index, const B* __restrict__ ikn, const StepRows* __restrict__ d,
    const unsigned long long* __restrict__ state, float eps
) {
    int g = blockIdx.x;
    for (int i = 0; i < d->count[g]; i++) {
        int t = d->first[g] + i;
        // The shared arrays of the position before this one are still being read.
        __syncthreads();
        qsa_index_fused_impl(index + t * 640, d->cos[t], d->sin[t], ikn, (B*)state[48 + g],
                             (B*)state[32 + g], d->past[t], eps);
    }
}

// Fused group_index + rms_norm + index_rope + tail clear when `n > 1`, `past % 4 == 0`, `n % 4 == 0`.
// Bit-exact with pack_index + group_index + qwen_rms + index_rope while eliminating workspace::zeros.
// Grid = (n / 4, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void qsa_index_chunk_fused(
    const B* __restrict__ index, const B* __restrict__ cos_tab, const B* __restrict__ sin_tab,
    const B* __restrict__ ikn, B* __restrict__ tail, B* __restrict__ compressed,
    int start, float eps
) {
    int g = blockIdx.x, j = threadIdx.x;
    __shared__ B s_mean[128], s_norm[128];
    __shared__ float sums[32], s_scale;
    float sum = 0.f;
    for (int i = 0; i < 4; i++) {
        sum += f(index[(size_t)(g * 4 + i) * 640 + 512 + j]);
    }
    s_mean[j] = b(sum * 0.25f);
    __syncthreads();
    if (j < 32) {
        float fv[4];
        #pragma unroll
        for (int v = 0; v < 4; v++) fv[v] = f(s_mean[j * 4 + v]);
        sums[j] = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
    }
    __syncthreads();
    if (j < 16) sums[j] += sums[j + 16]; __syncthreads();
    if (j < 8) sums[j] += sums[j + 8]; __syncthreads();
    if (j < 4) sums[j] += sums[j + 4]; __syncthreads();
    if (j < 2) sums[j] += sums[j + 2]; __syncthreads();
    if (j == 0) {
        sums[0] += sums[1];
        s_scale = rsqrtf(__fadd_rn(sums[0] / 128.f, eps));
    }
    __syncthreads();
    s_norm[j] = b((f(s_mean[j]) * s_scale) * (1.f + f(ikn[j])));
    __syncthreads();
    const B* cs = cos_tab + (size_t)(g * 4) * 64;
    const B* sn = sin_tab + (size_t)(g * 4) * 64;
    compressed[(size_t)(start + g) * 128 + j] = rotate(s_norm, j, cs, sn);
    if (g == 0) {
        for (int i = j; i < 1024; i += 128) tail[i] = 0;
    }
}

// Min-heap ordered by nonnegative score, then reverse group ID (later loses
// ties). For tests only, and for 65536 groups at most. The low 16 bits carry the original
// output slot: changing the enumeration order also changes softmax rounding.
using Candidate = unsigned long long;
__device__ Candidate candidate(float score, int group, int slot) {
    return (Candidate(__float_as_uint(score)) << 32)
         | (Candidate(65535 - group) << 16) | Candidate(slot);
}

// All complete groups fit on short contexts. On long contexts each lane
// scores one group at a time. Keep the best groups, then append the causal tail.
extern "C" __global__ void select_groups(const B* query,const B* compressed,int* picks,int past,int budget) {
    int t=blockIdx.x, j=threadIdx.x, valid=past+t+1;
    int groups=valid/4, keep=min(groups,budget/4);
    int* dst=picks+t*(budget+3);
    __shared__ Candidate heap[512];
    __shared__ int ids[512];
    __shared__ float batch[256];
    if(groups>keep) {
        for(int offset=0;offset<groups;offset+=256) {
            int g=offset+j;
            float score=0;
            if(g<groups) for(int h=0;h<4;h++) {
                float dot=0;
                for(int i=0;i<128;i++) dot+=f(query[t*512+h*128+i])*f(compressed[g*128+i]);
                score+=fmaxf(dot,0.f);
            }
            batch[j]=score;
            __syncthreads();
            if(j==0) for(int i=0;i<min(256,groups-offset);i++) {
                int g=offset+i;
                if(g<keep) {
                    ids[g]=g;
                    Candidate item=candidate(batch[i],g,g);
                    int pos=g;
                    while(pos>0) {
                        int parent=(pos-1)/2;
                        if(heap[parent]<=item) break;
                        heap[pos]=heap[parent];
                        pos=parent;
                    }
                    heap[pos]=item;
                    continue;
                }
                if(__float_as_uint(batch[i]) <= (unsigned)(heap[0]>>32)) continue;
                int slot=heap[0]&65535;
                ids[slot]=g;
                Candidate item=candidate(batch[i],g,slot);
                int pos=0;
                while(2*pos+1<keep) {
                    int child=2*pos+1;
                    if(child+1<keep && heap[child+1]<heap[child]) ++child;
                    if(heap[child]>=item) break;
                    heap[pos]=heap[child];
                    pos=child;
                }
                heap[pos]=item;
            }
            __syncthreads();
        }
    }
    for(int i=j;i<budget+3;i+=256) {
        int id=-1;
        if(i<keep*4) id=(groups>keep?ids[i/4]:i/4)*4+i%4;
        if(i>=budget && i-budget<valid%4) id=groups*4+i-budget;
        dst[i]=id;
    }
}

// Fast path when all complete groups fit inside the QSA budget.
__device__ __forceinline__ void select_groups_short_impl(int* __restrict__ dst, int valid, int budget) {
    int groups = valid / 4, keep = min(groups, budget / 4);
    for (int i = threadIdx.x; i < budget + 3; i += 256) {
        int id = -1;
        if (i < keep * 4) id = i;
        if (i >= budget && i - budget < valid % 4) id = groups * 4 + i - budget;
        dst[i] = id;
    }
}

extern "C" __global__ void select_groups_short(int* __restrict__ picks, int past, int budget) {
    int t = blockIdx.x;
    select_groups_short_impl(picks + t * (budget + 3), past + t + 1, budget);
}

// Grid = (rows, 1, 1), Block = (256, 1, 1), for a decode step without a row past the budget.
extern "C" __global__ void select_short_rows(int* __restrict__ picks, const StepRows* __restrict__ d, int budget) {
    int t = blockIdx.x;
    select_groups_short_impl(picks + t * (budget + 3), d->past[t] + 1, budget);
}

// Register-blocked 16x64 QSA group scoring with causal upper-triangle early exit and exact FP32 dot order.
// Grid = (cdiv(max_groups, 64), cdiv(q_tile_len, 16), 1), Block = (256, 1, 1).
// `scores` has `stride` columns. Only rows with more than `over` and at most `upto` groups are written.
__device__ __forceinline__ void score_qsa_groups_impl(
    const B* __restrict__ query, const B* __restrict__ compressed,
    float* __restrict__ scores, int past_base, int q_tile_len, int max_groups,
    int t0, int stride, int over, int upto
) {
    int g0 = blockIdx.x * 64;
    if (g0 >= (past_base + min(q_tile_len, t0 + 16)) / 4) return;
    __shared__ B s_q[16][512];
    __shared__ B s_comp[64][130];
    int tid = threadIdx.x;
    for (int idx = tid; idx < 16 * 512; idx += 256) {
        int q = idx >> 9, c = idx & 511;
        int tt = t0 + q;
        s_q[q][c] = (tt < q_tile_len) ? query[tt * 512 + c] : 0;
    }
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        int cg = idx >> 7, cc = idx & 127;
        int gg = g0 + cg;
        s_comp[cg][cc] = (gg < max_groups) ? compressed[gg * 128 + cc] : 0;
    }
    __syncthreads();
    int qg = tid >> 6, gl = tid & 63;
    int g = g0 + gl;
    if (g < max_groups) {
        int q0 = qg * 4;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int h = 0; h < 4; h++) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            int hb = h * 128;
            for (int i = 0; i < 128; i++) {
                float c = f(s_comp[gl][i]);
                d0 += f(s_q[q0 + 0][hb + i]) * c;
                d1 += f(s_q[q0 + 1][hb + i]) * c;
                d2 += f(s_q[q0 + 2][hb + i]) * c;
                d3 += f(s_q[q0 + 3][hb + i]) * c;
            }
            s0 += fmaxf(d0, 0.f);
            s1 += fmaxf(d1, 0.f);
            s2 += fmaxf(d2, 0.f);
            s3 += fmaxf(d3, 0.f);
        }
        float out_s[4] = {s0, s1, s2, s3};
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int ql = t0 + q0 + r;
            int lim = (past_base + ql + 1) / 4;
            if (ql < q_tile_len && g < lim && lim > over && lim <= upto) {
                scores[(size_t)ql * stride + g] = out_s[r];
            }
        }
    }
}

extern "C" __global__ void score_qsa_groups(
    const B* __restrict__ query, const B* __restrict__ compressed,
    float* __restrict__ scores, int past_base, int q_tile_len, int max_groups
) {
    score_qsa_groups_impl(query, compressed, scores, past_base, q_tile_len, max_groups,
                          blockIdx.y * 16, max_groups, -1, 0x7fffffff);
}

// Scores of the groups of a decode step, for the rows with more than `over` and at most `upto`
// complete groups. Grid = (cdiv(stride, 64), rows, 1), one column of blocks per group of rows.
extern "C" __global__ void score_rows(
    const B* __restrict__ query, const StepRows* __restrict__ d,
    const unsigned long long* __restrict__ state, float* __restrict__ scores,
    int stride, int over, int upto
) {
    int g = blockIdx.y, n = d->count[g];
    if (n == 0) return;
    int t = d->first[g], past = d->past[t];
    if ((past + n) / 4 <= over || (past + 1) / 4 > upto) return;
    score_qsa_groups_impl(query + t * 512, (const B*)state[32 + g], scores + (size_t)t * stride,
                          past, n, (past + n) / 4, 0, stride, over, upto);
}

// Helper defined at top of MMA section.

// Tensor Core (m16n8k16) 64x64 QSA group scoring for long contexts (max_groups > 1024).
// Bank-conflict-free s_q[64][136] + s_comp[64][136] (34 KiB static smem, 2 CTAs/SM).
// Grid = (cdiv(max_groups, 64), cdiv(q_tile_len, 64), 1), Block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void score_qsa_groups_mma(
    const B* __restrict__ query, const B* __restrict__ compressed,
    float* __restrict__ scores, int past_base, int q_tile_len, int max_groups
) {
#if __CUDA_ARCH__ >= 800
    int g0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    if (g0 >= (past_base + min(q_tile_len, t0 + 64)) / 4) return;
    __shared__ __align__(16) B s_q[64][136];
    __shared__ __align__(16) B s_comp[64][136];
    int tid = threadIdx.x;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx = tid + it * 256;
        int cg = idx >> 4, cu = idx & 15;
        int gg = g0 + cg;
        int gg_safe = (gg < max_groups) ? gg : 0;
        int sz = (gg < max_groups) ? 16 : 0;
        cp_async_ca_16_or_zero(
            &s_comp[cg][cu * 8],
            compressed + (size_t)gg_safe * 128 + cu * 8,
            sz
        );
    }

    int warp_id = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int warp_m = warp_id >> 1, warp_n = warp_id & 1;
    int q_base = warp_m * 16, w_g0 = warp_n * 32;
    int a_lane_row = q_base + (lane & 15), a_lane_col = (lane >> 4) << 3;
    int b_lane_row = lane & 7, b_lane_col = ((lane >> 3) & 1) << 3;
    float score[4][4] = {};

    for (int h = 0; h < 4; h++) {
        if (h > 0) __syncthreads();
        int hb = h * 128;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 256;
            int q = idx >> 4, cu = idx & 15;
            int tt = t0 + q;
            int tt_safe = (tt < q_tile_len) ? tt : 0;
            int sz = (tt < q_tile_len) ? 16 : 0;
            cp_async_ca_16_or_zero(
                &s_q[q][cu * 8],
                query + (size_t)tt_safe * 512 + hb + cu * 8,
                sz
            );
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
        __syncthreads();

        float hd[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            unsigned int a0, a1, a2, a3;
            ldmatrix_x4_b16(a0, a1, a2, a3, &s_q[a_lane_row][k + a_lane_col]);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                unsigned int b0, b1;
                ldmatrix_x2_b16(b0, b1, &s_comp[w_g0 + c * 8 + b_lane_row][k + b_lane_col]);
                mma_m16n8k16_bf16(hd[c], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            #pragma unroll
            for (int r = 0; r < 4; r++) score[c][r] += fmaxf(hd[c][r], 0.f);
        }
    }
    int ql0 = t0 + q_base + g, ql1 = ql0 + 8;
    int lim0 = (ql0 < q_tile_len) ? (past_base + ql0 + 1) / 4 : -1;
    int lim1 = (ql1 < q_tile_len) ? (past_base + ql1 + 1) / 4 : -1;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int gg0 = g0 + w_g0 + c * 8 + t * 2;
        if (ql0 < q_tile_len) {
            if (gg0 < lim0) scores[(size_t)ql0 * max_groups + gg0] = score[c][0];
            if (gg0 + 1 < lim0) scores[(size_t)ql0 * max_groups + gg0 + 1] = score[c][1];
        }
        if (ql1 < q_tile_len) {
            if (gg0 < lim1) scores[(size_t)ql1 * max_groups + gg0] = score[c][2];
            if (gg0 + 1 < lim1) scores[(size_t)ql1 * max_groups + gg0 + 1] = score[c][3];
        }
    }
#endif
}

// As `score_rows` with Tensor Cores, for the rows with more than `over` complete groups. The bits are
// those of `score_qsa_groups_mma`: a query sits in the same row of a tile and a group in the
// same column, the products of a head are added in the same order, and so are the heads. There a
// block has 64 queries and takes the heads in turn. Here it has the 16 that a step may have at
// most, so that each head gets warps of its own, and all that a block reads is loaded at once.
// Grid = (cdiv(stride, 64), rows, 1), Block = (256, 1, 1). One column of blocks per group of rows.
extern "C" __global__ __launch_bounds__(256, 2) void score_rows_mma(
    const B* __restrict__ query, const StepRows* __restrict__ d,
    const unsigned long long* __restrict__ state, float* __restrict__ scores,
    int stride, int over
) {
#if __CUDA_ARCH__ >= 800
    int n = d->count[blockIdx.y];
    if (n == 0) return;
    int first = d->first[blockIdx.y], past = d->past[first], g0 = blockIdx.x * 64;
    int groups = (past + n) / 4;
    if (groups <= over || g0 >= groups) return;
    const B* compressed = (const B*)state[32 + blockIdx.y];
    __shared__ __align__(16) B s_q[16][4 * 136];
    __shared__ __align__(16) B s_comp[64][136];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        int g = i >> 4, at = (i & 15) * 8;
        bool there = g0 + g < groups;
        cp_async_ca_16_or_zero(
            &s_comp[g][at], compressed + (size_t)(there ? g0 + g : 0) * 128 + at, there ? 16 : 0
        );
        int q = i >> 6, h = (i >> 4) & 3;
        bool row = q < n;
        cp_async_ca_16_or_zero(
            &s_q[q][h * 136 + at], query + (size_t)(first + (row ? q : 0)) * 512 + h * 128 + at,
            row ? 16 : 0
        );
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
    __syncthreads();

    // Two warps per head, 32 groups each.
    int h = tid >> 6, half = ((tid >> 5) & 1) * 32, lane = tid & 31, row = lane >> 2, t = lane & 3;
    float part[4][4] = {};
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        unsigned int a0, a1, a2, a3;
        ldmatrix_x4_b16(a0, a1, a2, a3, &s_q[lane & 15][h * 136 + k + ((lane >> 4) << 3)]);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            unsigned int b0, b1;
            ldmatrix_x2_b16(
                b0, b1, &s_comp[half + c * 8 + (lane & 7)][k + (((lane >> 3) & 1) << 3)]
            );
            mma_m16n8k16_bf16(part[c], a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();
    // No block needs its groups any more. Their place takes the parts of the heads.
    float (*s_part)[64][16] = (float (*)[64][16])s_comp;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int g = half + c * 8 + t * 2;
        s_part[h][g][row] = fmaxf(part[c][0], 0.f);
        s_part[h][g + 1][row] = fmaxf(part[c][1], 0.f);
        s_part[h][g][row + 8] = fmaxf(part[c][2], 0.f);
        s_part[h][g + 1][row + 8] = fmaxf(part[c][3], 0.f);
    }
    __syncthreads();
    for (int i = tid; i < n * 64; i += 256) {
        int q = i >> 6, g = i & 63, upto = (past + q + 1) / 4;
        if (upto <= over || g0 + g >= upto) continue;
        float score = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; h++) score += s_part[h][g][q];
        scores[(size_t)(first + q) * stride + g0 + g] = score;
    }
#endif
}

__device__ __forceinline__ unsigned int nonneg_score_bits(float s) {
    return (!(s > 0.f)) ? 0u : (__float_as_uint(s) & 0x7FFFFFFFu);
}

// Finds the descending histogram bin and preceding item count for `k_rem` in `hist[0..2047]`.
__device__ void radix_find_bin(
    int* hist, int j, int k_rem, int* out_bin, int* out_before, int* out_count
) {
    __shared__ int warp_tot[8];
    int c[8], tot = 0;
    int base = 2047 - j * 8;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        c[k] = hist[base - k];
        tot += c[k];
    }
    int inclusive = tot;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int prev = __shfl_up_sync(0xFFFFFFFFu, inclusive, off);
        if ((j & 31) >= off) inclusive += prev;
    }
    if ((j & 31) == 31) warp_tot[j >> 5] = inclusive;
    __syncthreads();
    int before = inclusive - tot;
    for (int w = 0; w < (j >> 5); w++) before += warp_tot[w];
    if (before < k_rem && before + tot >= k_rem) {
        int run = before;
        for (int k = 0; k < 8; k++) {
            if (run + c[k] >= k_rem) {
                *out_bin = base - k;
                *out_before = run;
                if (out_count) *out_count = c[k];
                break;
            }
            run += c[k];
        }
    }
    __syncthreads();
}

// 256-thread parallel 3-pass (11/10/10) radix top-512 selection, ascending tie-break, and bitonic sort.
__device__ __forceinline__ void select_groups_from_scores_impl(
    const float* __restrict__ row, int* __restrict__ dst, int valid, int budget
) {
    int j = threadIdx.x;
    int groups = valid / 4, keep = min(groups, budget / 4);
    if (groups <= keep) {
        for (int i = j; i < budget + 3; i += 256) {
            int id = -1;
            if (i < keep * 4) id = i;
            if (i >= budget && i - budget < valid % 4) id = groups * 4 + i - budget;
            dst[i] = id;
        }
        return;
    }
    __shared__ __align__(16) unsigned int s_work[8192];
    __shared__ int hist[2048];
    __shared__ int ids[512];
    __shared__ int s_bin, s_before, s_krem, above_cnt, tie_cnt, cand_cnt, s_bincnt, warp_cnts[8];
    __shared__ unsigned int s_prefix, s_thresh;
    unsigned int* cand_u = s_work;
    int* cand_g = (int*)(s_work + 2048);
    int (*w_hist)[2048] = (int (*)[2048])s_work;

    if (j == 0) {
        s_krem = keep;
        above_cnt = 0;
        tie_cnt = 0;
        cand_cnt = 0;
    }
    for (int i4 = j; i4 < 2048; i4 += 256) {
        ((uint4*)s_work)[i4] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    int head_pad = (int)((4u - (((size_t)row >> 2) & 3u)) & 3u);
    int head_lim = min(groups, head_pad);
    const float* row_a = row + head_lim;
    int rem = groups - head_lim;
    int rem4 = rem >> 2;
    int tail_off = head_lim + (rem4 << 2);

    // Pass 1: top 11 bits (`u >> 20` of 31-bit nonneg bits) using 4 warp-pair histograms + __match_any_sync.
    int wp = j >> 6;
    int zero_cnt = 0;
    auto add_p1 = [&](unsigned int b) {
        if (b == 0u) {
            ++zero_cnt;
        } else {
            unsigned int act = __activemask();
            unsigned int peers = __match_any_sync(act, b);
            int leader = __ffs(peers) - 1;
            if ((j & 31) == leader) {
                atomicAdd(&w_hist[wp][b], __popc(peers));
            }
        }
    };
    if (j < head_lim) add_p1(nonneg_score_bits(row[j]) >> 20);
    for (int g4 = j; g4 < rem4; g4 += 256) {
        float4 fv = ((const float4*)row_a)[g4];
        add_p1(nonneg_score_bits(fv.x) >> 20);
        add_p1(nonneg_score_bits(fv.y) >> 20);
        add_p1(nonneg_score_bits(fv.z) >> 20);
        add_p1(nonneg_score_bits(fv.w) >> 20);
    }
    if (j < (rem & 3)) add_p1(nonneg_score_bits(row[tail_off + j]) >> 20);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_down_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if ((j & 31) == 0 && zero_cnt > 0) {
        atomicAdd(&w_hist[wp][0], zero_cnt);
    }
    __syncthreads();
    for (int i = j; i < 2048; i += 256) {
        hist[i] = w_hist[0][i] + w_hist[1][i] + w_hist[2][i] + w_hist[3][i];
    }
    __syncthreads();
    radix_find_bin(hist, j, s_krem, &s_bin, &s_before, &s_bincnt);
    if (j == 0) {
        s_prefix = (unsigned int)s_bin;
        s_krem -= s_before;
    }
    for (int i = j; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();

    unsigned int p1 = s_prefix;
    if (s_bincnt <= 2048) {
        // 2-scan fast path: collect (> p1) directly and compact (== p1) into shared memory (up to 2048).
        auto emit_p1 = [&](int g, float v) {
            unsigned int u = nonneg_score_bits(v);
            unsigned int b1 = u >> 20;
            if (b1 > p1) {
                int pos = atomicAdd(&above_cnt, 1);
                ids[pos] = g;
            } else if (b1 == p1) {
                int cpos = atomicAdd(&cand_cnt, 1);
                if (cpos < 2048) {
                    cand_u[cpos] = u;
                    cand_g[cpos] = g;
                }
            }
        };
        if (j < head_lim) emit_p1(j, row[j]);
        for (int g4 = j; g4 < rem4; g4 += 256) {
            float4 fv = ((const float4*)row_a)[g4];
            int g0 = head_lim + (g4 << 2);
            emit_p1(g0 + 0, fv.x);
            emit_p1(g0 + 1, fv.y);
            emit_p1(g0 + 2, fv.z);
            emit_p1(g0 + 3, fv.w);
        }
        if (j < (rem & 3)) emit_p1(tail_off + j, row[tail_off + j]);
        __syncthreads();

        int n_cand = min(cand_cnt, 2048);
        if (cand_cnt <= 2048 && n_cand == s_krem) {
            for (int i = j; i < n_cand; i += 256) {
                ids[above_cnt + i] = cand_g[i];
            }
            __syncthreads();
        } else {
            for (int i = j; i < n_cand; i += 256) {
                atomicAdd(&hist[(cand_u[i] >> 10) & 1023u], 1);
            }
            __syncthreads();
            radix_find_bin(hist, j, s_krem, &s_bin, &s_before, nullptr);
            if (j == 0) {
                s_prefix = (p1 << 10) | (unsigned int)s_bin;
                s_krem -= s_before;
            }
            for (int i = j; i < 1024; i += 256) hist[i] = 0;
            __syncthreads();

            unsigned int p2 = s_prefix;
            for (int i = j; i < n_cand; i += 256) {
                unsigned int u = cand_u[i];
                if ((u >> 10) == p2) atomicAdd(&hist[u & 1023u], 1);
            }
            __syncthreads();
            radix_find_bin(hist, j, s_krem, &s_bin, &s_before, nullptr);
            if (j == 0) {
                s_thresh = (p2 << 10) | (unsigned int)s_bin;
                s_krem -= s_before;
            }
            __syncthreads();

            unsigned int thresh = s_thresh;
            int ties_needed = s_krem;
            for (int i = j; i < n_cand; i += 256) {
                unsigned int u = cand_u[i];
                if (u > thresh) {
                    int pos = atomicAdd(&above_cnt, 1);
                    ids[pos] = cand_g[i];
                } else if (u == thresh) {
                    int tpos = atomicAdd(&tie_cnt, 1);
                    if (tpos < 2048) hist[tpos] = cand_g[i];
                }
            }
            __syncthreads();

            if (tie_cnt > ties_needed) {
                int tc = min(tie_cnt, 2048);
                int m_pow = 2;
                #pragma unroll
                for (int bit = 0; bit < 10; ++bit) {
                    if (m_pow < tc) m_pow <<= 1;
                }
                for (int i = tc + j; i < m_pow; i += 256) {
                    hist[i] = 0x7FFFFFFF;
                }
                __syncthreads();
                int half_m = m_pow >> 1;
                for (int k = 2; k <= m_pow; k <<= 1) {
                    for (int step = k >> 1; step > 0; step >>= 1) {
                        for (int p = j; p < half_m; p += 256) {
                            int pos = ((p & ~(step - 1)) << 1) | (p & (step - 1));
                            int ixj = pos ^ step;
                            bool asc = ((pos & k) == 0);
                            int ia = hist[pos], ib = hist[ixj];
                            if ((asc && ia > ib) || (!asc && ia < ib)) {
                                hist[pos] = ib;
                                hist[ixj] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            for (int i = j; i < ties_needed; i += 256) {
                ids[above_cnt + i] = hist[i];
            }
            __syncthreads();
        }
    } else {
        // Pass 2: middle 10 bits for items matching Pass 1 (`float4` vectorized).
        auto add_p2 = [&](float v) {
            unsigned int u = nonneg_score_bits(v);
            if ((u >> 20) == p1) atomicAdd(&hist[(u >> 10) & 1023u], 1);
        };
        if (j < head_lim) add_p2(row[j]);
        for (int g4 = j; g4 < rem4; g4 += 256) {
            float4 fv = ((const float4*)row_a)[g4];
            add_p2(fv.x);
            add_p2(fv.y);
            add_p2(fv.z);
            add_p2(fv.w);
        }
        if (j < (rem & 3)) add_p2(row[tail_off + j]);
        __syncthreads();
        radix_find_bin(hist, j, s_krem, &s_bin, &s_before, nullptr);
        if (j == 0) {
            s_prefix = (p1 << 10) | (unsigned int)s_bin;
            s_krem -= s_before;
        }
        for (int i = j; i < 1024; i += 256) hist[i] = 0;
        __syncthreads();

        // Pass 3: low 10 bits for items matching Pass 2 (`float4` vectorized).
        unsigned int p2 = s_prefix;
        auto add_p3 = [&](float v) {
            unsigned int u = nonneg_score_bits(v);
            if ((u >> 10) == p2) atomicAdd(&hist[u & 1023u], 1);
        };
        if (j < head_lim) add_p3(row[j]);
        for (int g4 = j; g4 < rem4; g4 += 256) {
            float4 fv = ((const float4*)row_a)[g4];
            add_p3(fv.x);
            add_p3(fv.y);
            add_p3(fv.z);
            add_p3(fv.w);
        }
        if (j < (rem & 3)) add_p3(row[tail_off + j]);
        __syncthreads();
        radix_find_bin(hist, j, s_krem, &s_bin, &s_before, nullptr);
        if (j == 0) {
            s_thresh = (p2 << 10) | (unsigned int)s_bin;
            s_krem -= s_before;
        }
        __syncthreads();

        unsigned int thresh = s_thresh;
        int ties_needed = s_krem;
        auto emit_above = [&](int g, float v) {
            if (nonneg_score_bits(v) > thresh) {
                int pos = atomicAdd(&above_cnt, 1);
                ids[pos] = g;
            }
        };
        if (j < head_lim) emit_above(j, row[j]);
        for (int g4 = j; g4 < rem4; g4 += 256) {
            float4 fv = ((const float4*)row_a)[g4];
            int g0 = head_lim + (g4 << 2);
            emit_above(g0 + 0, fv.x);
            emit_above(g0 + 1, fv.y);
            emit_above(g0 + 2, fv.z);
            emit_above(g0 + 3, fv.w);
        }
        if (j < (rem & 3)) emit_above(tail_off + j, row[tail_off + j]);
        __syncthreads();

        int n_batches = (groups + 255) / 256;
        for (int b_idx = 0; b_idx < n_batches; b_idx++) {
            if (tie_cnt >= ties_needed) break;
            int g = b_idx * 256 + j;
            bool is_tie = (g < groups) && (nonneg_score_bits(row[g]) == thresh);
            unsigned int m = __ballot_sync(0xFFFFFFFFu, is_tie);
            if ((j & 31) == 0) warp_cnts[j >> 5] = __popc(m);
            __syncthreads();
            if (m) {
                int warp_off = 0;
                for (int w = 0; w < (j >> 5); w++) warp_off += warp_cnts[w];
                int lane_off = __popc(m & ((1u << (j & 31)) - 1u));
                int rank = tie_cnt + warp_off + lane_off;
                if (is_tie && rank < ties_needed) {
                    ids[above_cnt + rank] = g;
                }
            }
            __syncthreads();
            if (j == 0) {
                int batch_ties = 0;
                for (int w = 0; w < 8; w++) batch_ties += warp_cnts[w];
                tie_cnt = min(ties_needed, tie_cnt + batch_ties);
            }
            __syncthreads();
        }
    }

    for (int i = j; i < 512; i += 256) {
        if (i >= keep) ids[i] = 0x7FFFFFFF;
    }
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int step = k >> 1; step > 0; step >>= 1) {
            int pos = ((j & ~(step - 1)) << 1) | (j & (step - 1));
            int ixj = pos ^ step;
            bool asc = ((pos & k) == 0);
            int ia = ids[pos], ib = ids[ixj];
            if ((asc && ia > ib) || (!asc && ia < ib)) {
                ids[pos] = ib;
                ids[ixj] = ia;
            }
            __syncthreads();
        }
    }
    for (int i = j; i < budget + 3; i += 256) {
        int id = -1;
        if (i < keep * 4) id = ids[i / 4] * 4 + i % 4;
        if (i >= budget && i - budget < valid % 4) id = groups * 4 + i - budget;
        dst[i] = id;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void select_groups_from_scores(
    const float* __restrict__ scores, int* __restrict__ picks, int past, int budget, int max_groups
) {
    int t = blockIdx.x;
    select_groups_from_scores_impl(scores + (size_t)t * max_groups, picks + t * (budget + 3),
                                   past + t + 1, budget);
}

// Selection for a decode step. A row keeps its `budget / 4` best groups: the higher score first, and
// of equal scores the lower group. That names one set, so any way to find it gives the same picks.
// Rows of up to 8192 groups take one block. Longer rows are cut into slices of 4096 groups, one
// block each, that pass their own best on to the block of the row. Beyond 65536 groups those are
// more than one block reads, and a level between the two brings them down. Every lane holds `V`
// consecutive items in registers, and items leave in ascending order, so nothing is sorted.
// An item is the score as an integer, or -1 where there is none.
struct TopShared {
    int count[48];  // one per step of the search, so that no step has to clear the one before
    int warp[8];
    int item[512];
    int key[512];
};

__device__ __forceinline__ int score_key(float s) { return s > 0.f ? __float_as_int(s) : 0; }

// Writes the `keep` best of the `256 * V` items of a block to `s.item`, ascending, and their
// scores to `s.key`. With `all` there are no others. At least `keep` items have a score.
// Ends with a barrier.
template <int V>
__device__ __forceinline__ void top_items(const int (&key)[V], int keep, bool all, TopShared& s) {
    int j = threadIdx.x, w = j >> 5, lane = j & 31;
    int cut = -1;
    if (!all) {
        // The highest `cut` that at least `keep` items reach.
        if (j < 48) s.count[j] = 0;
        int top = 0;
        #pragma unroll
        for (int v = 0; v < V; v++) top = max(top, key[v]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
        if (lane == 0) s.warp[w] = top;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; i++) top = max(top, s.warp[i]);
        // Every lane takes the same steps: what they depend on is the same in the whole block.
        int low = 0, high = top + 1, used = 0;
        auto reach = [&](int at) {
            int n = 0;
            #pragma unroll
            for (int v = 0; v < V; v++) n += key[v] >= at;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) n += __shfl_xor_sync(0xFFFFFFFFu, n, off);
            if (lane == 0) atomicAdd(&s.count[used], n);
            __syncthreads();
            return s.count[used++];
        };
        bool done = false;
        // At most 9 steps down from the best score, then at most 30 halvings.
        for (int bit = 22; bit < 31 && top >> bit != 0; bit++) {
            int at = top - (1 << bit) + 1, n = reach(at);
            if (n >= keep) {
                low = at;
                done = n == keep;
                break;
            }
            high = at;
        }
        while (!done && high - low > 1) {
            int at = low + ((high - low) >> 1), n = reach(at);
            if (n >= keep) {
                low = at;
                done = n == keep;
            } else {
                high = at;
            }
        }
        cut = low;
        // With scores of zero only there was no step, and a lane may still read `s.warp`.
        __syncthreads();
    }
    // Items above the cut in the low half, items at the cut in the high half.
    int own = 0;
    #pragma unroll
    for (int v = 0; v < V; v++) own += key[v] > cut ? 1 : (!all && key[v] == cut ? 1 << 16 : 0);
    int upto = own;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int more = __shfl_up_sync(0xFFFFFFFFu, upto, off);
        if (lane >= off) upto += more;
    }
    if (lane == 31) s.warp[w] = upto;
    __syncthreads();
    int before = upto - own, total = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int n = s.warp[i];
        if (i < w) before += n;
        total += n;
    }
    int above = before & 0xFFFF, at_cut = before >> 16, ties = keep - (total & 0xFFFF);
    #pragma unroll
    for (int v = 0; v < V; v++) {
        bool better = key[v] > cut, tie = !all && key[v] == cut;
        if (better || (tie && at_cut < ties)) {
            int to = above + min(at_cut, ties);
            s.item[to] = j * V + v;
            s.key[to] = key[v];
        }
        above += better;
        at_cut += tie;
    }
    __syncthreads();
}

// Items `j * V ..` of `n` scores, for lane `j`.
template <int V>
__device__ __forceinline__ void load_scores(const float* __restrict__ row, int n, int (&key)[V]) {
    #pragma unroll
    for (int q = 0; q < V; q += 4) {
        int at = threadIdx.x * V + q;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (at < n) x = *(const float4*)(row + at);
        key[q] = at < n ? score_key(x.x) : -1;
        key[q + 1] = at + 1 < n ? score_key(x.y) : -1;
        key[q + 2] = at + 2 < n ? score_key(x.z) : -1;
        key[q + 3] = at + 3 < n ? score_key(x.w) : -1;
    }
}

// The best groups of one slice: 512 scores with their groups, in ascending order of the groups.
// Grid = (stride / 4096, rows, 1), Block = (256, 1, 1). A slice past the groups writes nothing.
extern "C" __global__ __launch_bounds__(256, 2) void select_slices(
    const float* __restrict__ scores, int2* __restrict__ best, const StepRows* __restrict__ d,
    int budget, int stride
) {
    int t = blockIdx.y, first = blockIdx.x * 4096;
    int groups = (d->past[t] + 1) / 4, here = min(4096, groups - first), keep = min(here, budget / 4);
    if (groups <= budget / 4 || here <= 0) return;
    __shared__ TopShared s;
    int key[16];
    load_scores(scores + (size_t)t * stride + first, here, key);
    top_items(key, keep, here == keep, s);
    best += ((size_t)t * (stride / 4096) + blockIdx.x) * 512;
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        best[i] = i < keep ? make_int2(s.key[i], first + s.item[i]) : make_int2(-1, 0);
    }
}

// Items `j * V ..` of the first `n` of `best`, for lane `j`. `n` is even.
template <int V>
__device__ __forceinline__ void load_best(const int2* __restrict__ best, int n, int (&key)[V]) {
    #pragma unroll
    for (int q = 0; q < V; q += 2) {
        int at = threadIdx.x * V + q;
        int4 x = make_int4(-1, 0, -1, 0);
        if (at < n) x = *(const int4*)(best + at);
        key[q] = x.x;
        key[q + 1] = x.z;
    }
}

// The level between, for rows with room for more than 65536 groups: of what eight slices left in
// `best`, 4096 items, the 512 best go to `merged`, with their groups and still in ascending order.
// No group that a row keeps is lost: it is among the 512 best of any part that it lies in.
// Grid = (stride / 32768, rows, 1), Block = (256, 1, 1). A part past the groups writes nothing.
extern "C" __global__ __launch_bounds__(256, 2) void merge_slices(
    const int2* __restrict__ best, int2* __restrict__ merged, const StepRows* __restrict__ d,
    int budget, int stride
) {
    int t = blockIdx.y, first = blockIdx.x * 32768;
    int groups = (d->past[t] + 1) / 4, here = min(32768, groups - first), keep = min(here, budget / 4);
    if (groups <= budget / 4 || here <= 0) return;
    __shared__ TopShared s;
    int key[16];
    best += (size_t)t * (stride / 4096) * 512 + blockIdx.x * 4096;
    // Only the slices that hold groups were written. The first of them has `keep` scores.
    load_best(best, (here + 4095) / 4096 * 512, key);
    top_items(key, keep, false, s);
    merged += ((size_t)t * (stride / 32768) + blockIdx.x) * 512;
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        merged[i] = i < keep ? make_int2(s.key[i], best[s.item[i]].y) : make_int2(-1, 0);
    }
}

// `from` holds the scores of a row, or with `sliced` its best: 512 for every `sliced` groups.
template <int V>
__device__ __forceinline__ void select_row(
    const void* __restrict__ from, int* __restrict__ dst, int groups, int budget, int sliced,
    TopShared& s
) {
    int j = threadIdx.x;
    const int2* best = (const int2*)from;
    int key[V];
    if (sliced) {
        // Only the slices that hold groups were written.
        load_best(best, (groups + sliced - 1) / sliced * 512, key);
    } else {
        load_scores((const float*)from, groups, key);
    }
    top_items(key, budget / 4, false, s);
    #pragma unroll
    for (int i = j; i < 512; i += 256) {
        if (i >= budget / 4) break;
        int g = s.item[i];
        if (sliced) g = best[g].y;
        #pragma unroll
        for (int c = 0; c < 4; c++) dst[i * 4 + c] = g * 4 + c;
    }
}

// Picks of every row: the tokens of its best groups, then those of the group that is not full.
// Grid = (rows, 1, 1), Block = (256, 1, 1). Rows within the budget take every group.
// Beyond 8192 groups per row `select_slices` fills `best` first. Up to 65536 groups per row:
// `select_merged_rows` is for more.
extern "C" __global__ __launch_bounds__(256, 2) void select_rows(
    const float* __restrict__ scores, const int2* __restrict__ best, int* __restrict__ picks,
    const StepRows* __restrict__ d, int budget, int stride
) {
    int t = blockIdx.x, valid = d->past[t] + 1, groups = valid / 4;
    int* dst = picks + t * (budget + 3);
    if (groups <= budget / 4) {
        select_groups_short_impl(dst, valid, budget);
        return;
    }
    __shared__ TopShared s;
    int sliced = stride > 8192 ? 4096 : 0;
    const void* from = scores + (size_t)t * stride;
    if (sliced) from = best + (size_t)t * (stride / 4096) * 512;
    switch (sliced ? stride / 2048 : stride / 256) {
        case 4: select_row<4>(from, dst, groups, budget, sliced, s); break;
        case 8: select_row<8>(from, dst, groups, budget, sliced, s); break;
        case 16: select_row<16>(from, dst, groups, budget, sliced, s); break;
        default: select_row<32>(from, dst, groups, budget, sliced, s); break;
    }
    if (threadIdx.x < 3) {
        dst[budget + threadIdx.x] = threadIdx.x < valid % 4 ? groups * 4 + threadIdx.x : -1;
    }
}

// As `select_rows`, from what `merge_slices` left. For a stride of 131072 or 262144 groups.
extern "C" __global__ __launch_bounds__(256, 2) void select_merged_rows(
    const int2* __restrict__ merged, int* __restrict__ picks, const StepRows* __restrict__ d,
    int budget, int stride
) {
    int t = blockIdx.x, valid = d->past[t] + 1, groups = valid / 4;
    int* dst = picks + t * (budget + 3);
    if (groups <= budget / 4) {
        select_groups_short_impl(dst, valid, budget);
        return;
    }
    __shared__ TopShared s;
    const int2* from = merged + (size_t)t * (stride / 32768) * 512;
    if (stride <= 131072) {
        select_row<8>(from, dst, groups, budget, 32768, s);
    } else {
        select_row<16>(from, dst, groups, budget, 32768, s);
    }
    if (threadIdx.x < 3) {
        dst[budget + threadIdx.x] = threadIdx.x < valid % 4 ? groups * 4 + threadIdx.x : -1;
    }
}

__device__ void sparse_attention_impl(const B* q,const B* keys,const B* values,
    const B* qg,const int* picks,B* out,int past,int budget) {
    int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;
    int valid=past+t+1, full=min(valid/4*4,budget), count=full+valid%4;
    const int* row=picks+t*(budget+3);
    __shared__ float scores[2051], sq[256], rmax[256], scale;
    __shared__ int idx[2051];
    Kv ks=kv_keys(keys), vs=kv_values(keys,values);
    sq[j] = f(q[t*4096+h*256+j]);
    for(int i=j;i<count;i+=256) idx[i]=row[i<full?i:budget+i-full]*2+h/8;
    __syncthreads();
    for(int i=j/32;i<count;i+=8) {
        float dot=0;
        for(int c=j%32;c<256;c+=32) dot+=sq[c]*f(kv_get(ks,idx[i],c));
        dot=warp_sum(dot);
        if(j%32==0) scores[i]=dot*(1.f/16.f);
    }
    __syncthreads();
    float local_max=scores[0];
    for(int i=j;i<count;i+=256) local_max=fmaxf(local_max,scores[i]);
    rmax[j]=local_max;
    __syncthreads();
    for(int stride=128;stride>0;stride>>=1) {
        if(j<stride) rmax[j]=fmaxf(rmax[j],rmax[j+stride]);
        __syncthreads();
    }
    float maximum=rmax[0];
    for(int i=j;i<count;i+=256) scores[i]=expf(scores[i]-maximum);
    __syncthreads();
    if(j==0) {
        float sum=0;
        for(int i=0;i<count;i++) sum+=scores[i];
        scale=1.f/sum;
    }
    __syncthreads();
    float sum=0;
    for(int i=0;i<count;i++) sum+=scores[i]*f(kv_get(vs,idx[i],j));
    float gate=f(b(sigmoid(f(qg[t*8192+h*512+256+j]))));
    out[t*4096+h*256+j]=b(f(b(sum*scale))*gate);
}

// Eight warps share the softmax row for one (query, head).
extern "C" __global__ void sparse_attention(const B* q,const B* keys,const B* values,
    const B* qg,const int* picks,B* out,int past,int budget) {
    sparse_attention_impl(q,keys,values,qg,picks,out,past,budget);
}

// The rows of a decode step that see at most 256 tokens. Grid = (rows, 16, 1), Block = (256, 1, 1).
extern "C" __global__ void sparse_attention_rows(const B* q,const StepRows* d,
    const unsigned long long* state,const B* qg,const int* picks,B* out,int budget) {
    int t=blockIdx.x, g=d->group[t];
    if(d->past[t]>=256) return;
    sparse_attention_impl(q,(const B*)state[g],(const B*)state[16+g],qg,picks,out,d->past[t]-t,budget);
}

// Shared-KV 8-head GQA tile loop over [range_start, range_end) in online softmax state.
__device__ void gqa_online_scan(
    int kv_h, int range_start, int range_end, int full, int budget,
    const int* __restrict__ row, const B* __restrict__ keys, const B* __restrict__ values,
    const float (*sq)[256], float* m, float* l, float* acc
) {
    __shared__ B s_kv[32][264];
    __shared__ int s_tok[32];
    __shared__ float s_scores[8][32], s_m[8], s_l[8], s_alpha[8];
    int j = threadIdx.x, qh_w = j >> 5, lane = j & 31;
    if (j < 8) {
        s_m[j] = m[j];
        s_l[j] = l[j];
    }
    __syncthreads();
    Kv ks = kv_keys(keys), vs = kv_values(keys, values);
    for (int base = range_start; base < range_end; base += 32) {
        int tile = min(32, range_end - base);
        if (j < tile) {
            int i = base + j;
            s_tok[j] = row[i < full ? i : budget + i - full];
        }
        __syncthreads();
        for (int r = qh_w; r < tile; r += 8) {
            *(uint4*)&s_kv[r][lane * 8] = kv_get8(ks, (size_t)s_tok[r] * 2 + kv_h, lane);
        }
        __syncthreads();
        for (int r = 0; r < tile; r++) {
            float dot = 0.f;
            for (int c = lane; c < 256; c += 32) dot += sq[qh_w][c] * f(s_kv[r][c]);
            dot = warp_sum(dot);
            if (lane == 0) s_scores[qh_w][r] = dot * (1.f / 16.f);
        }
        __syncwarp();
        float sc = (lane < tile) ? s_scores[qh_w][lane] : -__int_as_float(0x7f800000);
        float tile_max = sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off));
        }
        float new_m = fmaxf(s_m[qh_w], tile_max);
        float alpha = (s_l[qh_w] == 0.f) ? 0.f : expf(s_m[qh_w] - new_m);
        float p = (lane < tile) ? expf(sc - new_m) : 0.f;
        if (lane < tile) s_scores[qh_w][lane] = p;
        float sum_p = warp_sum(p);
        if (lane == 0) {
            s_l[qh_w] = s_l[qh_w] * alpha + sum_p;
            s_m[qh_w] = new_m;
            s_alpha[qh_w] = alpha;
        }
        __syncthreads();
        for (int r = qh_w; r < tile; r += 8) {
            *(uint4*)&s_kv[r][lane * 8] = kv_get8(vs, (size_t)s_tok[r] * 2 + kv_h, lane);
        }
        __syncthreads();
        #pragma unroll
        for (int qh = 0; qh < 8; qh++) acc[qh] *= s_alpha[qh];
        for (int r = 0; r < tile; r++) {
            float v = f(s_kv[r][j]);
            #pragma unroll
            for (int qh = 0; qh < 8; qh++) acc[qh] += s_scores[qh][r] * v;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int qh = 0; qh < 8; qh++) {
        m[qh] = s_m[qh];
        l[qh] = s_l[qh];
    }
}

// GQA-shared online sparse attention for prefill / blocks past 256 tokens (8 query heads share 1 KV head load).
// Grid = (n, 2, 1), Block = (256, 1, 1).
extern "C" __global__ void sparse_attention_gqa(
    const B* __restrict__ q, const B* __restrict__ keys, const B* __restrict__ values,
    const B* __restrict__ qg, const int* __restrict__ picks, B* __restrict__ out,
    int past, int budget
) {
    int t = blockIdx.x, kv_h = blockIdx.y, j = threadIdx.x;
    int valid = past + t + 1, full = min(valid / 4 * 4, budget), count = full + valid % 4;
    const int* row = picks + t * (budget + 3);
    __shared__ float sq[8][256];
    float m[8], l[8], acc[8];
    #pragma unroll
    for (int qh = 0; qh < 8; qh++) {
        sq[qh][j] = f(q[t * 4096 + (kv_h * 8 + qh) * 256 + j]);
        m[qh] = -__int_as_float(0x7f800000);
        l[qh] = 0.f;
        acc[qh] = 0.f;
    }
    __syncthreads();
    gqa_online_scan(kv_h, 0, count, full, budget, row, keys, values, sq, m, l, acc);
    #pragma unroll
    for (int qh = 0; qh < 8; qh++) {
        int h = kv_h * 8 + qh;
        float gate = f(b(sigmoid(f(qg[t * 8192 + h * 512 + 256 + j]))));
        out[t * 4096 + h * 256 + j] = b(f(b(acc[qh] / l[qh])) * gate);
    }
}

__device__ void sparse_attention_gqa_split_impl(
    const B* __restrict__ q, const B* __restrict__ keys, const B* __restrict__ values,
    const int* __restrict__ picks, float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_acc, int past, int budget, int kv_h
) {
    int split = blockIdx.x, j = threadIdx.x;
    int valid = past + 1, full = min(valid / 4 * 4, budget), count = full + valid % 4;
    int chunk = (count + 15) / 16;
    int start = split * chunk, end = min(count, start + chunk);
    float m[8], l[8], acc[8];
    #pragma unroll
    for (int qh = 0; qh < 8; qh++) {
        m[qh] = -__int_as_float(0x7f800000);
        l[qh] = 0.f;
        acc[qh] = 0.f;
    }
    if (start < end) {
        __shared__ float sq[8][256];
        #pragma unroll
        for (int qh = 0; qh < 8; qh++) {
            sq[qh][j] = f(q[(kv_h * 8 + qh) * 256 + j]);
        }
        __syncthreads();
        gqa_online_scan(kv_h, start, end, full, budget, picks, keys, values, sq, m, l, acc);
    }
    int base_s = kv_h * 16 + split;
    if (j < 8) {
        part_m[base_s * 8 + j] = m[j];
        part_l[base_s * 8 + j] = l[j];
    }
    #pragma unroll
    for (int qh = 0; qh < 8; qh++) {
        part_acc[(base_s * 8 + qh) * 256 + j] = acc[qh];
    }
}

// Split-KV GQA decode phase 1: 16 splits x 2 KV heads = 32 CTAs for n = 1 past 256 tokens.
// Grid = (16, 2, 1), Block = (256, 1, 1).
extern "C" __global__ void sparse_attention_gqa_split(
    const B* __restrict__ q, const B* __restrict__ keys, const B* __restrict__ values,
    const int* __restrict__ picks, float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_acc, int past, int budget
) {
    sparse_attention_gqa_split_impl(q, keys, values, picks, part_m, part_l, part_acc, past, budget,
                                    blockIdx.y);
}

// The rows of a decode step that see more than 256 tokens. Grid = (16, 2 * rows, 1).
extern "C" __global__ void sparse_attention_split_rows(
    const B* __restrict__ q, const StepRows* __restrict__ d,
    const unsigned long long* __restrict__ state,
    const int* __restrict__ picks, float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_acc, int budget
) {
    int t = blockIdx.y >> 1, g = d->group[t];
    if (d->past[t] < 256) return;
    sparse_attention_gqa_split_impl(
        q + t * 4096, (const B*)state[g], (const B*)state[16 + g], picks + t * (budget + 3),
        part_m + t * 256, part_l + t * 256, part_acc + t * 65536, d->past[t], budget, blockIdx.y & 1
    );
}

// Split-KV GQA decode phase 2: combines 16 splits per query head (1 CTA/head) and applies output sigmoid gate.
// Grid = (16, 1, 1), Block = (256, 1, 1).
__device__ __forceinline__ void sparse_attention_gqa_reduce_impl(
    const B* __restrict__ qg, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ part_acc, B* __restrict__ out
) {
    int h = blockIdx.x, kv_h = h >> 3, qh = h & 7, j = threadIdx.x;
    float m = -__int_as_float(0x7f800000);
    float l = 0.f;
    float acc = 0.f;
    #pragma unroll
    for (int s = 0; s < 16; s++) {
        int base_s = kv_h * 16 + s;
        float pm = part_m[base_s * 8 + qh];
        float pl = part_l[base_s * 8 + qh];
        if (pl == 0.f) continue;
        float new_m = fmaxf(m, pm);
        float a = (l == 0.f) ? 0.f : expf(m - new_m);
        float b_s = expf(pm - new_m);
        acc = acc * a + part_acc[(base_s * 8 + qh) * 256 + j] * b_s;
        l = l * a + pl * b_s;
        m = new_m;
    }
    float gate = f(b(sigmoid(f(qg[h * 512 + 256 + j]))));
    out[h * 256 + j] = b(f(b(acc / l)) * gate);
}

extern "C" __global__ void sparse_attention_gqa_reduce(
    const B* __restrict__ qg, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ part_acc, B* __restrict__ out
) {
    sparse_attention_gqa_reduce_impl(qg, part_m, part_l, part_acc, out);
}

// Second phase of `sparse_attention_split_rows`. Grid = (16, rows, 1), Block = (256, 1, 1).
extern "C" __global__ void sparse_attention_reduce_rows(
    const B* __restrict__ qg, const StepRows* __restrict__ d, const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ part_acc, B* __restrict__ out
) {
    int t = blockIdx.y;
    if (d->past[t] < 256) return;
    sparse_attention_gqa_reduce_impl(qg + t * 8192, part_m + t * 256, part_l + t * 256,
                                     part_acc + t * 65536, out + t * 4096);
}

#if __CUDA_ARCH__ >= 800
// Brings one head of the keys or values of the first `n` of 32 tokens into shared memory as BF16,
// with zeros after them. All 128 threads call it. What they wrote is there after the next
// `cp.async.commit_group`, `cp.async.wait_group 0` and `__syncthreads`, in this order, and until
// then no thread may read `s_kv`.
__device__ __forceinline__ void kv_tile(B (*s_kv)[264], Kv from, const int* tok, int n, int kv_h) {
    int tid = threadIdx.x;
#ifdef KV_PLAIN
    if (n == 32) {
        #pragma unroll
        for (int it = 0; it < 8; it++) {
            int idx = it * 128 + tid;
            int r = idx >> 5, cu = idx & 31;
            cp_async_ca_16_or_zero(
                &s_kv[r][cu * 8],
                (const B*)from.data + (size_t)tok[r] * 512 + kv_h * 256 + cu * 8,
                16
            );
        }
    } else {
        #pragma unroll
        for (int it = 0; it < 8; it++) {
            int idx = it * 128 + tid;
            int r = idx >> 5, cu = idx & 31;
            int tok_r = (r < n) ? tok[r] : 0;
            int sz = (r < n) ? 16 : 0;
            cp_async_ca_16_or_zero(
                &s_kv[r][cu * 8],
                (const B*)from.data + (size_t)tok_r * 512 + kv_h * 256 + cu * 8,
                sz
            );
        }
    }
#else
    #pragma unroll
    for (int it = 0; it < 4; it++) {
        int idx = it * 128 + tid;
        int r = idx >> 4, cu = (idx & 15) * 2;
        // Nothing of a token that is not there, not even zero times its scale.
        uint4 x = make_uint4(0u, 0u, 0u, 0u), y = x;
        if (r < n) {
            size_t block = (size_t)tok[r] * 2 + kv_h;
            x = kv_get8(from, block, cu);
            y = kv_get8(from, block, cu + 1);
        }
        *(uint4*)&s_kv[r][cu * 8] = x;
        *(uint4*)&s_kv[r][cu * 8 + 8] = y;
    }
#endif
}
#endif

// Shared-Q + cp.async 4-CTA/SM Tensor Core (m16n8k16) GQA online sparse attention.
// Uses cp.async.ca (L1-cached) so concurrent queries share compressed KV tokens in L1/L2.
// Grid = (n, 2, 1), Block = (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void sparse_attention_gqa_mma(
    const B* __restrict__ q, const B* __restrict__ keys, const B* __restrict__ values,
    const B* __restrict__ qg, const int* __restrict__ picks, B* __restrict__ out,
    int past, int budget
) {
#if __CUDA_ARCH__ >= 800
    int t_tok = blockIdx.x, kv_h = blockIdx.y, tid = threadIdx.x;
    int valid = past + t_tok + 1, full = min(valid / 4 * 4, budget), count = full + valid % 4;
    const int* row = picks + (size_t)t_tok * (budget + 3);
    int w = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;

    __shared__ __align__(16) B s_q[8][264];
    __shared__ __align__(16) B s_kv[32][264];
    __shared__ __align__(16) B s_p[8][64];
    __shared__ int s_tok[2][64];
    __shared__ float s_wmax[8][4], s_wsum[8][4];

    for (int idx = tid; idx < 256; idx += 128) {
        int qh = idx >> 5, cu = idx & 31;
        *(uint4*)&s_q[qh][cu * 8] = *(const uint4*)&q[(size_t)t_tok * 4096 + (kv_h * 8 + qh) * 256 + cu * 8];
    }

    int first_tile = min(64, count);
    if (tid < first_tile) {
        s_tok[0][tid] = row[tid < full ? tid : budget + tid - full];
    }
    int step = 0;
    float m_reg = -__int_as_float(0x7f800000);
    float l_reg = 0.f;
    float acc[8][2] = {};
    Kv ks = kv_keys(keys), vs = kv_values(keys, values);
    __syncthreads();

    for (int base = 0; base < count; base += 64) {
        int tile = min(64, count - base);
        int tile0 = min(32, tile);
        int tile1 = tile - tile0;

        if (base > 0) __syncthreads();
        kv_tile(s_kv, ks, s_tok[step], tile0, kv_h);
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
        __syncthreads();

        float p_d0[4] = {};
        int b_kv_row = w * 8 + (lane & 7);
        int b_kv_col = ((lane >> 3) & 1) << 3;
        #pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            int k = ks * 16;
            unsigned int a0 = *(const unsigned int*)&s_q[g][k + t * 2];
            unsigned int a2 = *(const unsigned int*)&s_q[g][k + 8 + t * 2];
            unsigned int b0, b1;
            ldmatrix_x2_b16(b0, b1, &s_kv[b_kv_row][k + b_kv_col]);
            mma_m16n8k16_bf16(p_d0, a0, 0u, a2, 0u, b0, b1);
        }

        float p_d1[4] = {};
        if (tile1 > 0) {
            __syncthreads();
            kv_tile(s_kv, ks, s_tok[step] + 32, tile1, kv_h);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                int k = ks * 16;
                unsigned int a0 = *(const unsigned int*)&s_q[g][k + t * 2];
                unsigned int a2 = *(const unsigned int*)&s_q[g][k + 8 + t * 2];
                unsigned int b0, b1;
                ldmatrix_x2_b16(b0, b1, &s_kv[b_kv_row][k + b_kv_col]);
                mma_m16n8k16_bf16(p_d1, a0, 0u, a2, 0u, b0, b1);
            }
        }

        int col0 = w * 8 + t * 2, col1 = 32 + col0;
        float s0 = (col0 < tile) ? (p_d0[0] * (1.f / 16.f)) : -__int_as_float(0x7f800000);
        float s1 = (col0 + 1 < tile) ? (p_d0[1] * (1.f / 16.f)) : -__int_as_float(0x7f800000);
        float s2 = (col1 < tile) ? (p_d1[0] * (1.f / 16.f)) : -__int_as_float(0x7f800000);
        float s3 = (col1 + 1 < tile) ? (p_d1[1] * (1.f / 16.f)) : -__int_as_float(0x7f800000);

        float wm = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, 1));
        wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, 2));
        if (t == 0) s_wmax[g][w] = wm;
        __syncthreads();

        kv_tile(s_kv, vs, s_tok[step], tile0, kv_h);
        asm volatile("cp.async.commit_group;\n");

        float tile_max = fmaxf(fmaxf(s_wmax[g][0], s_wmax[g][1]), fmaxf(s_wmax[g][2], s_wmax[g][3]));
        float nm = fmaxf(m_reg, tile_max);
        B bp0 = (col0 < tile) ? b(expf(s0 - nm)) : 0;
        B bp1 = (col0 + 1 < tile) ? b(expf(s1 - nm)) : 0;
        B bp2 = (col1 < tile) ? b(expf(s2 - nm)) : 0;
        B bp3 = (col1 + 1 < tile) ? b(expf(s3 - nm)) : 0;
        s_p[g][col0] = bp0;
        s_p[g][col0 + 1] = bp1;
        s_p[g][col1] = bp2;
        s_p[g][col1 + 1] = bp3;
        float ws = (f(bp0) + f(bp1)) + (f(bp2) + f(bp3));
        ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 1);
        ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 2);
        if (t == 0) s_wsum[g][w] = ws;

        if (base + 64 < count) {
            int next_base = base + 64;
            int next_tile = min(64, count - next_base);
            if (tid < next_tile) {
                int ni = next_base + tid;
                s_tok[step ^ 1][tid] = row[ni < full ? ni : budget + ni - full];
            }
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        float al = (l_reg == 0.f) ? 0.f : expf(m_reg - nm);
        l_reg = l_reg * al + ((s_wsum[g][0] + s_wsum[g][1]) + (s_wsum[g][2] + s_wsum[g][3]));
        m_reg = nm;
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            acc[c][0] *= al;
            acc[c][1] *= al;
        }
        if (tile0 == 32) {
            #pragma unroll
            for (int kt = 0; kt < 32; kt += 16) {
                unsigned int a0 = *(const unsigned int*)&s_p[g][kt + t * 2];
                unsigned int a2 = *(const unsigned int*)&s_p[g][kt + 8 + t * 2];
                int sub_row = kt + ((lane >> 3) & 1) * 8 + (lane & 7);
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    unsigned int b0, b1;
                    ldmatrix_x2_trans_b16(b0, b1, &s_kv[sub_row][w * 64 + c * 8]);
                    float d[4] = {acc[c][0], acc[c][1], 0.f, 0.f};
                    mma_m16n8k16_bf16(d, a0, 0u, a2, 0u, b0, b1);
                    acc[c][0] = d[0];
                    acc[c][1] = d[1];
                }
            }
        } else {
            for (int kt = 0; kt < tile0; kt += 16) {
                unsigned int a0 = *(const unsigned int*)&s_p[g][kt + t * 2];
                unsigned int a2 = *(const unsigned int*)&s_p[g][kt + 8 + t * 2];
                int sub_row = kt + ((lane >> 3) & 1) * 8 + (lane & 7);
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    unsigned int b0, b1;
                    ldmatrix_x2_trans_b16(b0, b1, &s_kv[sub_row][w * 64 + c * 8]);
                    float d[4] = {acc[c][0], acc[c][1], 0.f, 0.f};
                    mma_m16n8k16_bf16(d, a0, 0u, a2, 0u, b0, b1);
                    acc[c][0] = d[0];
                    acc[c][1] = d[1];
                }
            }
        }
        if (tile1 > 0) {
            __syncthreads();
            kv_tile(s_kv, vs, s_tok[step] + 32, tile1, kv_h);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
            __syncthreads();

            if (tile1 == 32) {
                #pragma unroll
                for (int kt = 32; kt < 64; kt += 16) {
                    unsigned int a0 = *(const unsigned int*)&s_p[g][kt + t * 2];
                    unsigned int a2 = *(const unsigned int*)&s_p[g][kt + 8 + t * 2];
                    int sub_row = (kt - 32) + ((lane >> 3) & 1) * 8 + (lane & 7);
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        unsigned int b0, b1;
                        ldmatrix_x2_trans_b16(b0, b1, &s_kv[sub_row][w * 64 + c * 8]);
                        float d[4] = {acc[c][0], acc[c][1], 0.f, 0.f};
                        mma_m16n8k16_bf16(d, a0, 0u, a2, 0u, b0, b1);
                        acc[c][0] = d[0];
                        acc[c][1] = d[1];
                    }
                }
            } else {
                for (int kt = 32; kt < tile; kt += 16) {
                    unsigned int a0 = *(const unsigned int*)&s_p[g][kt + t * 2];
                    unsigned int a2 = *(const unsigned int*)&s_p[g][kt + 8 + t * 2];
                    int sub_row = (kt - 32) + ((lane >> 3) & 1) * 8 + (lane & 7);
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        unsigned int b0, b1;
                        ldmatrix_x2_trans_b16(b0, b1, &s_kv[sub_row][w * 64 + c * 8]);
                        float d[4] = {acc[c][0], acc[c][1], 0.f, 0.f};
                        mma_m16n8k16_bf16(d, a0, 0u, a2, 0u, b0, b1);
                        acc[c][0] = d[0];
                        acc[c][1] = d[1];
                    }
                }
            }
        }
        step ^= 1;
    }

    int h = kv_h * 8 + g;
    float denom = l_reg;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        int d0 = w * 64 + c * 8 + t * 2;
        unsigned int qg_pair = *(const unsigned int*)&qg[(size_t)t_tok * 8192 + h * 512 + 256 + d0];
        float g0 = f(b(sigmoid(f((B)(qg_pair & 0xFFFFu)))));
        float g1 = f(b(sigmoid(f((B)(qg_pair >> 16)))));
        B o0 = b(f(b(acc[c][0] / denom)) * g0);
        B o1 = b(f(b(acc[c][1] / denom)) * g1);
        *(unsigned int*)&out[(size_t)t_tok * 4096 + h * 256 + d0] =
            (unsigned int)o0 | ((unsigned int)o1 << 16);
    }
#endif
}
