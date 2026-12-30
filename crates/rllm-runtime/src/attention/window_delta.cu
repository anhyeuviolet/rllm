// The window kernels are kept beside the plain attention kernels so they use
// the same inline arithmetic and StepRows definition. This file is included
// by the second module compiled for window launches.

// Window form of the depthwise convolution. The caller keeps x until commit.
extern "C" __global__ void delta_conv_window_rows(const B* x, const B* w, const StepRows* d,
    const unsigned long long* state, B* y) {
    int g = blockIdx.y, n = d->count[g];
    if (n == 0) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    B v[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) v[j] = ((const B*)state[g])[c * 4 + j];
    size_t at = (size_t)d->first[g] * 8192;
    for (int t = 0; t < n; t++) {
        #pragma unroll
        for (int j = 0; j < 3; j++) v[j] = v[j + 1];
        v[3] = x[at + (size_t)t * 8192 + c];
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) sum += f(v[j]) * f(w[c * 4 + j]);
        float z = f(b(sum));
        y[at + (size_t)t * 8192 + c] = b(z * sigmoid(z));
    }
}

// Commit the first k projected rows into the four-entry channel history.
extern "C" __global__ void delta_conv_commit_rows(const B* x, const StepRows* d,
    const unsigned long long* state, const int* accepted) {
    int g = blockIdx.y, n = accepted[g];
    if (n <= 0) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    B v[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) v[j] = ((const B*)state[g])[c * 4 + j];
    size_t at = (size_t)d->first[g] * 8192;
    for (int t = 0; t < n; t++) {
        #pragma unroll
        for (int j = 0; j < 3; j++) v[j] = v[j + 1];
        v[3] = x[at + (size_t)t * 8192 + c];
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) ((B*)state[g])[c * 4 + j] = v[j];
}


// The recurrent window has the same four-column tile as `delta_step_rows`.
// State is read into registers once, and only the journal is written.
// Grid = (32, 4 * rows, 1), Block = (128, 1, 1).
extern "C" __global__ void delta_window_rows(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ beta,
    const B* __restrict__ log_a, const B* __restrict__ bias,
    const StepRows* __restrict__ d, const unsigned long long* __restrict__ state,
    B* __restrict__ out, float* __restrict__ journal
) {
    int g = blockIdx.y >> 2;
    int h = blockIdx.x;
    if (d->count[g] <= 0) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = (blockIdx.y & 3) * 32 + lane;
    int row_base = warp_id * 32;
    __shared__ float sq[128], sk[128], s_mem[4][32], s_sum[4][32], s_decay, s_rate;
    float column[32];
    #pragma unroll
    for (int r = 0; r < 32; r++)
        column[r] = ((const float*)state[16 + g])[(h * 128 + row_base + r) * 128 + j];
    int kh_base = (h >> 1) * 128;
    for (int i = 0; i < d->count[g]; i++) {
        int t = d->first[g] + i;
        if (warp_id == 0) {
            float x0 = f(qkv[t * 8192 + kh_base + lane]);
            float x1 = f(qkv[t * 8192 + kh_base + lane + 32]);
            float x2 = f(qkv[t * 8192 + kh_base + lane + 64]);
            float x3 = f(qkv[t * 8192 + kh_base + lane + 96]);
            float y0 = f(qkv[t * 8192 + 2048 + kh_base + lane]);
            float y1 = f(qkv[t * 8192 + 2048 + kh_base + lane + 32]);
            float y2 = f(qkv[t * 8192 + 2048 + kh_base + lane + 64]);
            float y3 = f(qkv[t * 8192 + 2048 + kh_base + lane + 96]);
            float q0 = __fmul_rn(x0, x0), q1 = __fmul_rn(x1, x1), q2 = __fmul_rn(x2, x2), q3 = __fmul_rn(x3, x3);
            float k0 = __fmul_rn(y0, y0), k1 = __fmul_rn(y1, y1), k2 = __fmul_rn(y2, y2), k3 = __fmul_rn(y3, y3);
            float qsum = (q0 + q2) + (q1 + q3), ksum = (k0 + k2) + (k1 + k3);
            for (int stride = 16; stride > 0; stride >>= 1) {
                qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, stride);
                ksum += __shfl_down_sync(0xFFFFFFFFu, ksum, stride);
            }
            float q_inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, qsum, 0) + 1e-6f);
            float k_sc = rsqrtf(__shfl_sync(0xFFFFFFFFu, ksum, 0) + 1e-6f);
            float q_rs128 = rsqrtf(128.f);
            sq[lane] = (x0 * q_inv) * q_rs128;
            sq[lane + 32] = (x1 * q_inv) * q_rs128;
            sq[lane + 64] = (x2 * q_inv) * q_rs128;
            sq[lane + 96] = (x3 * q_inv) * q_rs128;
            sk[lane] = y0 * k_sc;
            sk[lane + 32] = y1 * k_sc;
            sk[lane + 64] = y2 * k_sc;
            sk[lane + 96] = y3 * k_sc;
            if (lane == 0) {
                float z = f(a[t * 32 + h]) + f(bias[h]);
                float dt = z > 20.f ? z : log1pf(expf(z));
                s_decay = expf(-expf(f(log_a[h])) * dt);
                s_rate = f(b(sigmoid(f(beta[t * 32 + h]))));
            }
        }
        __syncthreads();
        float decay = s_decay, rate = s_rate;
        float mem_part = 0.f;
        #pragma unroll
        for (int r = 0; r < 32; r++) mem_part += __fmul_rn(column[r], decay) * sk[row_base + r];
        s_mem[warp_id][lane] = mem_part;
        __syncthreads();
        float mem = (s_mem[0][lane] + s_mem[1][lane]) + (s_mem[2][lane] + s_mem[3][lane]);
        float delta = (f(qkv[t * 8192 + 4096 + h * 128 + j]) - mem) * rate;
        size_t slot = ((size_t)t * 32 + h) * 257;
        if (lane == 0 && warp_id == 0) journal[slot] = decay;
        journal[slot + 1 + row_base + lane] = sk[row_base + lane];
        journal[slot + 129 + j] = delta;
        float sum_part = 0.f;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            float c = __fmul_rn(column[r], decay);
            c = delta_state_update(c, sk[row_base + r], delta);
            column[r] = c;
            sum_part += c * sq[row_base + r];
        }
        s_sum[warp_id][lane] = sum_part;
        __syncthreads();
        if (warp_id == 0) {
            float sum = (s_sum[0][lane] + s_sum[1][lane]) + (s_sum[2][lane] + s_sum[3][lane]);
            out[t * 4096 + h * 128 + j] = b(sum);
        }
    }
}

// Apply only the first k updates from each group's journal and write state once.
// Grid = (32, 4 * rows, 1), Block = (128, 1, 1).
extern "C" __global__ void delta_commit_rows(
    const StepRows* __restrict__ d, const unsigned long long* __restrict__ state,
    const int* __restrict__ accepted, const float* __restrict__ journal
) {
    int g = blockIdx.y >> 2, h = blockIdx.x;
    if (d->count[g] <= 0 || accepted[g] <= 0) return;
    int lane = threadIdx.x & 31, warp_id = threadIdx.x >> 5;
    int j = (blockIdx.y & 3) * 32 + lane, row_base = warp_id * 32;
    float column[32];
    #pragma unroll
    for (int r = 0; r < 32; r++)
        column[r] = ((const float*)state[16 + g])[(h * 128 + row_base + r) * 128 + j];
    int k = accepted[g];
    for (int i = 0; i < k; i++) {
        size_t slot = ((size_t)(d->first[g] + i) * 32 + h) * 257;
        float decay = journal[slot];
        for (int r = 0; r < 32; r++) {
            float sk = journal[slot + 1 + row_base + r];
            float delta = journal[slot + 129 + j];
            float c = __fmul_rn(column[r], decay);
            column[r] = delta_state_update(c, sk, delta);
        }
    }
    #pragma unroll
    for (int r = 0; r < 32; r++)
        ((float*)state[16 + g])[(h * 128 + row_base + r) * 128 + j] = column[r];
}

