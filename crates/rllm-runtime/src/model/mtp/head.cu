// Smaller copies of the `lm_head`, 2048 numbers a row, that only draft tokens. See head.rs.
// Compiled behind RUNTIME_CUDA_SRC.
//
// A launch reads its copy once for 1 to 4 rows of `x`. No logits are written: every warp keeps the
// best token of its rows of the head, every block writes the best of its warps, and `head_final`
// takes the best of all blocks. Of equals the lowest token is the best, whatever the order.

struct Best {
    float value;
    unsigned int id;
    unsigned int bad; // logits that were not finite
};

__device__ __forceinline__ Best nothing() {
    Best b = {-__int_as_float(0x7f800000), 0xFFFFFFFFu, 0u};
    return b;
}

__device__ __forceinline__ void offer(Best& b, float value, unsigned int id) {
    if (value > b.value || (value == b.value && id < b.id)) {
        b.value = value;
        b.id = id;
    }
}

// A BF16 logit, as the sampler compares them.
__device__ __forceinline__ void offer_logit(Best& b, float logit, unsigned int id) {
    unsigned short bits = f32_to_bf16_rne(logit);
    if ((bits & 0x7F80u) == 0x7F80u) b.bad += 1u;
    else offer(b, bf16_to_f32(bits), id);
}

__device__ __forceinline__ void join(Best& b, const Best& other) {
    b.bad += other.bad;
    offer(b, other.value, other.id);
}

// `best` counts in lane 0 of every warp. Parts of one row of `x` stand together, one for each block.
template <int M>
__device__ __forceinline__ void write_parts(const Best* best, Best* part) {
    __shared__ Best warps[M][8];
    if ((threadIdx.x & 31u) == 0u) {
        #pragma unroll
        for (int m = 0; m < M; ++m) warps[m][threadIdx.x >> 5] = best[m];
    }
    __syncthreads();
    if (threadIdx.x < (unsigned int)M) {
        Best b = warps[threadIdx.x][0];
        for (unsigned int i = 1; i < blockDim.x >> 5; ++i) join(b, warps[threadIdx.x][i]);
        part[threadIdx.x * gridDim.x + blockIdx.x] = b;
    }
}

// Four words for each row of `x`, as `vocab_max_final` writes them. Grid = (rows, 1, 1), Block =
// (256, 1, 1).
extern "C" __global__ void head_final(const Best* part, unsigned int parts, unsigned int* out) {
    __shared__ Best all[256];
    part += (unsigned long long)blockIdx.x * parts;
    Best b = nothing();
    for (unsigned int i = threadIdx.x; i < parts; i += 256u) join(b, part[i]);
    all[threadIdx.x] = b;
    for (unsigned int half = 128u; half; half >>= 1) {
        __syncthreads();
        if (threadIdx.x < half) join(all[threadIdx.x], all[threadIdx.x + half]);
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        out += blockIdx.x * 4u;
        out[0] = __float_as_uint(all[0].value);
        out[1] = all[0].id;
        out[2] = all[0].bad;
        out[3] = 0u;
    }
}

// ---- FP8 (E4M3), one scale for each row -------------------------------------------------------

// Codes and scale of every row: its largest value becomes 448. The scale of a row that is not
// finite is NaN. One warp for a row, Block = (256, 1, 1).
extern "C" __global__ void head_pack_fp8(
    const unsigned short* w, unsigned char* codes, float* scales, unsigned int vocab
) {
    unsigned int row = blockIdx.x * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (row >= vocab) return;
    unsigned long long at = (unsigned long long)row * 2048u + lane * 64u;
    unsigned int top = 0u;
    for (int i = 0; i < 64; ++i) top = max(top, (unsigned int)w[at + i] & 0x7FFFu);
    for (int offset = 16; offset > 0; offset >>= 1) {
        top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, offset));
    }
    float scale = top == 0u ? 1.0f : bf16_to_f32((unsigned short)top) / 448.0f;
    if (top >= 0x7F80u) scale = __int_as_float(0x7FC00000);
    if (lane == 0u) scales[row] = scale;
    for (int i = 0; i < 64; ++i) codes[at + i] = f32_to_e4m3fn_rne(bf16_to_f32(w[at + i]) / scale);
}

// Byte `i` of a word as E4M3 times 2^-120: its exponent and mantissa moved to where FP32 has them,
// which is right for subnormals and zeros too.
__device__ __forceinline__ float e4m3_low(unsigned int word, int i) {
    return __int_as_float(((int)(word << (24 - 8 * i)) >> 4) & 0x87F00000);
}

// Rows of the head that a warp takes, four at a time.
#define FP8_ROWS 32u

// Grid = (cdiv(vocab, 8 * FP8_ROWS), 1, 1), Block = (256, 1, 1), shared memory = 4096 * M.
template <int M>
__device__ __forceinline__ void head_fp8_impl(
    const unsigned short* __restrict__ x,
    const uint4* __restrict__ codes,
    const float* __restrict__ scales,
    unsigned int vocab,
    Best* __restrict__ part
) {
    extern __shared__ __align__(16) unsigned short sx[];
    // 2^64 keeps the products with codes of 2^-129 to 2^-111 far from the subnormals of FP32.
    for (unsigned int i = threadIdx.x; i < 2048u * M; i += blockDim.x) {
        sx[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) * 18446744073709551616.0f);
    }
    __syncthreads();
    unsigned int lane = threadIdx.x & 31u;
    unsigned int first = (blockIdx.x * 8u + (threadIdx.x >> 5)) * FP8_ROWS;
    Best best[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) best[m] = nothing();
    for (unsigned int row = first; row < first + FP8_ROWS && first < vocab; row += 4u) {
        float sum[4][M];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int m = 0; m < M; ++m) sum[r][m] = 0.0f;
        }
        #pragma unroll
        for (unsigned int step = 0; step < 4u; ++step) {
            unsigned int col = step * 32u + lane;
            uint4 xv[M][2];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                xv[m][0] = ((const uint4*)sx)[m * 256u + col * 2u];
                xv[m][1] = ((const uint4*)sx)[m * 256u + col * 2u + 1u];
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint4 wv = codes[(unsigned long long)(row + r) * 128u + col];
                unsigned int word[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float v = e4m3_low(word[i >> 2], i & 3);
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint4 xs = xv[m][i >> 3];
                        unsigned int two = (i & 4) ? ((i & 2) ? xs.w : xs.z) : ((i & 2) ? xs.y : xs.x);
                        float xf = __uint_as_float((i & 1) ? two & 0xFFFF0000u : two << 16);
                        sum[r][m] = __fmaf_rn(xf, v, sum[r][m]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float scale = scales[row + r] * 72057594037927936.0f; // 2^56, what 64 leaves of 120
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float dot = warp_sum(sum[r][m]);
                if (lane == 0u) offer_logit(best[m], dot * scale, row + r);
            }
        }
    }
    write_parts<M>(best, part);
}

#define HEAD_FP8(NAME, M) \
extern "C" __global__ void NAME(const unsigned short* x, const uint4* codes, const float* scales, \
    unsigned int vocab, Best* part) { head_fp8_impl<M>(x, codes, scales, vocab, part); }
HEAD_FP8(head_fp8_1, 1)
HEAD_FP8(head_fp8_2, 2)
HEAD_FP8(head_fp8_3, 3)
HEAD_FP8(head_fp8_4, 4)

// ---- Two bits, then exact rows ----------------------------------------------------------------

// Random signs, then a Hadamard transform without its factor: every number becomes a sum of all
// 2048, so no column of the head weighs more than another. `v` lies in shared memory.
__device__ __forceinline__ float turn_sign(float v, unsigned int i) {
    return ((i * 2654435761u) >> 16) & 1u ? -v : v;
}

__device__ __forceinline__ void turn(float* v) {
    for (unsigned int half = 1024u; half; half >>= 1) {
        __syncthreads();
        for (unsigned int p = threadIdx.x; p < 1024u; p += blockDim.x) {
            unsigned int i = ((p & ~(half - 1u)) << 1) | (p & (half - 1u));
            float a = v[i], b = v[i + half];
            v[i] = a + b;
            v[i + half] = a - b;
        }
    }
    __syncthreads();
}

// The sum of `a` of all 256 threads, in thread 0.
__device__ __forceinline__ float block_sum(float a) {
    __shared__ float s[256];
    s[threadIdx.x] = a;
    for (unsigned int half = 128u; half; half >>= 1) {
        __syncthreads();
        if (threadIdx.x < half) s[threadIdx.x] += s[threadIdx.x + half];
    }
    __syncthreads();
    a = s[0];
    __syncthreads();
    return a;
}

// Rows of the head of which a warp reads the best one in BF16, four at a time.
#define TWO_ROWS 64u

// The two-bit rows of a warp are tokens `vocab / TWO_ROWS` apart. Neighbours in the vocabulary are
// often rivals, and only one of a group gets to the exact logits.
__device__ __forceinline__ unsigned int token_of(unsigned int row, unsigned int vocab) {
    return (row % TWO_ROWS) * (vocab / TWO_ROWS) + row / TWO_ROWS;
}

// Turned rows in the levels -3, -1, 1 and 3 of a width of its own for each
// row. That width is the best for a normal distribution. The scale is <v, v> / <v, levels>, which
// makes the product of a row with itself right. It is NaN for a row that is not finite.
// Number i of a row is in byte i % 4 of word i / 16, at bit 2 * (i / 4 % 4) of the byte.
// Grid = (vocab, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void head_pack_two(
    const unsigned short* w, unsigned int* codes, float* scales, unsigned int vocab
) {
    __shared__ float v[2048];
    w += (unsigned long long)token_of(blockIdx.x, vocab) * 2048u;
    for (unsigned int i = threadIdx.x; i < 2048u; i += 256u) {
        v[i] = turn_sign(bf16_to_f32(w[i]), i);
    }
    turn(v);
    float square = 0.0f, along = 0.0f;
    for (unsigned int i = threadIdx.x; i < 2048u; i += 256u) square = __fmaf_rn(v[i], v[i], square);
    square = block_sum(square);
    float width = __fsqrt_rn(square * (1.0f / 2048.0f)) * 0.9957f;
    __shared__ unsigned char level[2048];
    for (unsigned int i = threadIdx.x; i < 2048u; i += 256u) {
        unsigned int code = v[i] >= width ? 3u : v[i] >= 0.0f ? 2u : v[i] >= -width ? 1u : 0u;
        level[i] = (unsigned char)code;
        along = __fmaf_rn(v[i], (float)(2 * (int)code - 3), along);
    }
    along = block_sum(along);
    if (threadIdx.x == 0u) scales[blockIdx.x] = square == 0.0f ? 0.0f : square / along;
    if (threadIdx.x < 128u) {
        unsigned int word = 0u;
        for (unsigned int i = 0; i < 16u; ++i) {
            word |= (unsigned int)level[threadIdx.x * 16u + i] << (8u * (i & 3u) + 2u * (i >> 2));
        }
        codes[(unsigned long long)blockIdx.x * 128u + threadIdx.x] = word;
    }
}

// Words of a turned row of `x`: 2048 signed bytes, their sum, and three to stay aligned.
#define TURNED 516u

// A turned row times 127 / its largest number, to the nearest. Grid = (rows, 1, 1), Block =
// (256, 1, 1). What it makes of a row that is not finite does not matter: the exact rows see that.
extern "C" __global__ void head_turn(const unsigned short* x, unsigned int* out) {
    __shared__ float v[2048];
    x += blockIdx.x * 2048u;
    out += blockIdx.x * TURNED;
    for (unsigned int i = threadIdx.x; i < 2048u; i += 256u) v[i] = turn_sign(bf16_to_f32(x[i]), i);
    turn(v);
    __shared__ float tops[256];
    float top = 0.0f;
    for (unsigned int i = threadIdx.x; i < 2048u; i += 256u) top = fmaxf(top, fabsf(v[i]));
    tops[threadIdx.x] = top;
    for (unsigned int half = 128u; half; half >>= 1) {
        __syncthreads();
        if (threadIdx.x < half) tops[threadIdx.x] = fmaxf(tops[threadIdx.x], tops[threadIdx.x + half]);
    }
    __syncthreads();
    float to = tops[0] > 0.0f ? 127.0f / tops[0] : 0.0f;
    int sum = 0;
    for (unsigned int word = threadIdx.x; word < 512u; word += 256u) {
        unsigned int bytes = 0u;
        for (unsigned int i = 0; i < 4u; ++i) {
            int q = (int)rintf(v[word * 4u + i] * to);
            sum += q;
            bytes |= ((unsigned int)q & 0xFFu) << (8u * i);
        }
        out[word] = bytes;
    }
    __shared__ int sums[8];
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    if ((threadIdx.x & 31u) == 0u) sums[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (int i = 1; i < 8; ++i) sum += sums[i];
        out[512] = (unsigned int)sum;
    }
}

// A warp holds its rows of the head in two bits against the turned rows. All of that is in
// integers but for the scale of the row. Of the best row by those it takes the logit as
// `bf16_gemv_rows_impl` does, bit for bit, and only these logits are held against each other.
// A lane has the same 64 columns of every row, so it keeps its part of `x` in registers.
// Grid = (cdiv(vocab, 4 * TWO_ROWS), 1, 1), Block = (128, 1, 1).
template <int M>
__device__ __forceinline__ void head_two_impl(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ turned,
    const uint4* __restrict__ codes,
    const float* __restrict__ scales,
    const unsigned short* __restrict__ head,
    unsigned int vocab,
    Best* __restrict__ part
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int first = (blockIdx.x * 4u + (threadIdx.x >> 5)) * TWO_ROWS;
    int xq[M][16], sum[M];
    float top[M];
    unsigned int at[M];
    Best best[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const unsigned int* row = turned + m * TURNED;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4 v = ((const uint4*)row)[lane * 4u + k];
            xq[m][k * 4] = (int)v.x;
            xq[m][k * 4 + 1] = (int)v.y;
            xq[m][k * 4 + 2] = (int)v.z;
            xq[m][k * 4 + 3] = (int)v.w;
        }
        sum[m] = (int)row[512];
        top[m] = -__int_as_float(0x7f800000);
        at[m] = first;
        best[m] = nothing();
    }
    if (first < vocab) {
        for (unsigned int row = first; row < first + TWO_ROWS; row += 4u) {
            uint4 c[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) c[r] = codes[(unsigned long long)(row + r) * 32u + lane];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                unsigned int word[4] = {c[r].x, c[r].y, c[r].z, c[r].w};
                int dot[M];
                #pragma unroll
                for (int m = 0; m < M; ++m) dot[m] = 0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    unsigned int level = (word[i >> 2] >> (2 * (i & 3))) & 0x03030303u;
                    #pragma unroll
                    for (int m = 0; m < M; ++m) dot[m] = __dp4a((int)level, xq[m][i], dot[m]);
                }
                float scale = scales[row + r];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    int d = dot[m];
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        d += __shfl_down_sync(0xFFFFFFFFu, d, offset);
                    }
                    float value = scale * (float)(2 * d - 3 * sum[m]);
                    if (lane == 0u && value > top[m]) {
                        top[m] = value;
                        at[m] = row + r;
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            unsigned int row = token_of(__shfl_sync(0xFFFFFFFFu, at[m], 0), vocab);
            const uint4* wr = (const uint4*)(head + (unsigned long long)row * 2048u);
            const uint4* xr = (const uint4*)(x + m * 2048u);
            float acc = 0.0f;
            #pragma unroll
            for (unsigned int step = 0; step < 8u; ++step) {
                unsigned int col = step * 32u + lane;
                acc += bf16_dot8_u4(xr[col], wr[col]);
            }
            float logit = warp_sum(acc);
            if (lane == 0u) offer_logit(best[m], logit, row);
        }
    }
    write_parts<M>(best, part);
}

#define HEAD_TWO(NAME, M) \
extern "C" __global__ void NAME(const unsigned short* x, const unsigned int* turned, \
    const uint4* codes, const float* scales, const unsigned short* head, unsigned int vocab, \
    Best* part) { head_two_impl<M>(x, turned, codes, scales, head, vocab, part); }
HEAD_TWO(head_two_1, 1)
HEAD_TWO(head_two_2, 2)
HEAD_TWO(head_two_3, 3)
HEAD_TWO(head_two_4, 4)
