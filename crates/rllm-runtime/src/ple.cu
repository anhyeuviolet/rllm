using B = unsigned short;
__device__ float f(B x) { return bf16_to_f32(x); }
__device__ B b(float x) { return f32_to_bf16_rne(x); }
__device__ float rounded(float x) { return f(b(x)); }

// One block per (token, residual stream). An eager BF16 multiply
// precedes the FP32 reduction. The sum itself is returned as BF16.
extern "C" __global__ void ple_gate(const B* key, const B* query,
                                    const B* value, B* gated) {
    int lane = threadIdx.x;
    unsigned long long row = blockIdx.x * 2048ull;
    unsigned long long v = (blockIdx.x / 4) * 2048ull;
    __shared__ float partial[256];
    float sum = 0;
    for (int j = lane; j < 2048; j += 256)
        sum += rounded(f(key[row+j]) * f(query[row+j]));
    partial[lane] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane+stride];
        __syncthreads();
    }
    if (lane == 0) {
        float score = rounded(rounded(partial[0]) / sqrtf(2048.f));
        float root = rounded(sqrtf(fmaxf(fabsf(score), rounded(1.e-6f))));
        float gate = score == 0 ? 0 : copysignf(root, score);
        partial[0] = rounded(1.f / (1.f + expf(-gate)));
    }
    __syncthreads();
    for (int j = lane; j < 2048; j += 256)
        gated[row+j] = b(partial[0] * f(value[v+j]));
}

// One lane per channel. The nine previous normalized inputs cover
// the three delayed taps. Weights are ordered oldest to newest.
__device__ __forceinline__ void ple_conv_impl(const B* x, const B* w, B* history,
                                              B* gated, unsigned n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    B h[9];
    for (int j = 0; j < 9; ++j) h[j] = history[9*c+j];
    for (unsigned t = 0; t < n; ++t) {
        unsigned long long i = t * 8192ull + c;
        float sum = 0;
        for (int j = 0; j < 3; ++j) sum += f(w[4*c+j]) * f(h[3*j]);
        float z = rounded(sum + f(w[4*c+3]) * f(x[i]));
        float silu = rounded(z / (1.f + expf(-z)));
        gated[i] = b(f(gated[i]) + silu);
        for (int j = 0; j < 8; ++j) h[j] = h[j+1];
        h[8] = x[i];
    }
    for (int j = 0; j < 9; ++j) history[9*c+j] = h[j];
}
extern "C" __global__ void ple_conv(const B* x, const B* w, B* history,
                                    B* gated, unsigned n) {
    ple_conv_impl(x, w, history, gated, n);
}

// The rows of a decode step, see `StepRows`. `state` holds the history of each group.
// Grid = (32, rows, 1), Block = (256, 1, 1). One column of blocks per group.
extern "C" __global__ void ple_conv_rows(const B* x, const B* w, const StepRows* d,
                                         const unsigned long long* state, B* gated) {
    int g = blockIdx.y;
    if (d->count[g] == 0) return;
    unsigned long long at = d->first[g] * 8192ull;
    ple_conv_impl(x + at, w, (B*)state[g], gated + at, d->count[g]);
}

// Bit-exact tiled FIR 4-tap depthwise convolution (dilation=3, 4 channels/thread) for n > 1.
// Grid = (8, cdiv(n, 32), 1), Block = (256, 1, 1).
extern "C" __global__ void ple_conv_parallel(
    const B* __restrict__ x,
    const B* __restrict__ w,
    const B* __restrict__ history,
    B* __restrict__ gated,
    unsigned int n
) {
    int c4 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    int t0 = (int)blockIdx.y * 32;
    int t_end = min((int)n, t0 + 32);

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

    B h[4][9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int st = t0 - 9 + k;
        if (st < 0) {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                h[ch][k] = history[9 * (c4 + ch) + 9 + st];
            }
        } else {
            uint2 xv = *(const uint2*)(&x[(size_t)st * 8192 + c4]);
            h[0][k] = (B)(xv.x & 0xFFFFu);
            h[1][k] = (B)(xv.x >> 16);
            h[2][k] = (B)(xv.y & 0xFFFFu);
            h[3][k] = (B)(xv.y >> 16);
        }
    }

    for (int t = t0; t < t_end; ++t) {
        size_t row_off = (size_t)t * 8192 + c4;
        uint2 xv = *(const uint2*)(&x[row_off]);
        uint2 gv = *(const uint2*)(&gated[row_off]);
        B cur[4] = {
            (B)(xv.x & 0xFFFFu),
            (B)(xv.x >> 16),
            (B)(xv.y & 0xFFFFu),
            (B)(xv.y >> 16),
        };
        B g_cur[4] = {
            (B)(gv.x & 0xFFFFu),
            (B)(gv.x >> 16),
            (B)(gv.y & 0xFFFFu),
            (B)(gv.y >> 16),
        };
        B out_ch[4];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            float sum = 0.f;
            sum += wf[ch][0] * f(h[ch][0]);
            sum += wf[ch][1] * f(h[ch][3]);
            sum += wf[ch][2] * f(h[ch][6]);
            float z = rounded(sum + wf[ch][3] * f(cur[ch]));
            float silu = rounded(z / (1.f + expf(-z)));
            out_ch[ch] = b(f(g_cur[ch]) + silu);
            #pragma unroll
            for (int j = 0; j < 8; ++j) h[ch][j] = h[ch][j + 1];
            h[ch][8] = cur[ch];
        }
        *(uint2*)(&gated[row_off]) = make_uint2(
            (unsigned int)out_ch[0] | ((unsigned int)out_ch[1] << 16),
            (unsigned int)out_ch[2] | ((unsigned int)out_ch[3] << 16)
        );
    }
}

// Updates PLE convolution history after `ple_conv_parallel`.
// Grid = (32, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void ple_conv_save_history(
    const B* __restrict__ x,
    B* __restrict__ history,
    unsigned int n
) {
    int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    B old[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) old[j] = history[9 * c + j];
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        int st = (int)n - 9 + j;
        history[9 * c + j] = (st < 0) ? old[9 + st] : x[(size_t)st * 8192 + c];
    }
}
