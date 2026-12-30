// Kernels of the image encoder (src/vision). Header-free, compiled by NVRTC with its defaults,
// which contract a * b + c into one FMA: where the reference rounds a product on its own (torch
// runs every operation as a kernel of its own), __fmul_rn and __fadd_rn keep the rounding.

#define HIDDEN 1152
#define HEADS 16
#define HD 72          // head dim
#define ANGLES 36      // cos and sin of a patch, used twice over the head
#define BR 64          // queries of an attention block: four warps of 16
#define BC 64          // keys of an attention tile
#define VSTRIDE 72     // halves of a row of the V tile in shared memory: 64 keys and 8 of padding
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float vbf(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short vround(float x) {
    unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((bits >> 16) | 0x0040u);
    }
    return (unsigned short)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

// u8 patches -> BF16 pixel values, by the table of the 256 values.
extern "C" __global__ void vision_pixels(const unsigned char* __restrict__ src,
                                         const unsigned short* __restrict__ table,
                                         unsigned short* __restrict__ dst, unsigned int count) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        dst[i] = table[src[i]];
    }
}

// The patch embedding's bias, added to its rounded product as the convolution of torch does,
// and then the interpolated position: four float32 products of a BF16 row of the table, summed
// in order, rounded to BF16 and added. Rows from `row0` on, `rows` of them; `x` starts at row0.
extern "C" __global__ void vision_embed(unsigned short* __restrict__ x,
                                        const unsigned short* __restrict__ bias,
                                        const unsigned short* __restrict__ table,
                                        const int* __restrict__ index,
                                        const float* __restrict__ weight,
                                        unsigned int row0, unsigned int rows,
                                        unsigned int with_bias, unsigned int with_position) {
    unsigned int count = rows * HIDDEN;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned int r = i / HIDDEN, c = i % HIDDEN;
        float v = vbf(x[i]);
        if (with_bias) {
            v = vbf(vround(__fadd_rn(v, vbf(bias[c]))));
        }
        if (with_position) {
            const int* at = index + (size_t)(row0 + r) * 4;
            const float* w = weight + (size_t)(row0 + r) * 4;
            float p = __fmul_rn(vbf(table[(size_t)at[0] * HIDDEN + c]), w[0]);
            p = __fadd_rn(p, __fmul_rn(vbf(table[(size_t)at[1] * HIDDEN + c]), w[1]));
            p = __fadd_rn(p, __fmul_rn(vbf(table[(size_t)at[2] * HIDDEN + c]), w[2]));
            p = __fadd_rn(p, __fmul_rn(vbf(table[(size_t)at[3] * HIDDEN + c]), w[3]));
            v = __fadd_rn(v, vbf(vround(p)));
        }
        x[i] = vround(v);
    }
}

// LayerNorm over rows of 1152 with bias: one warp a row, mean and variance in float32 by two
// passes, as torch: gamma * (rstd * (x - mean)) + beta.
extern "C" __global__ void vision_norm(const unsigned short* __restrict__ x,
                                       unsigned short* __restrict__ y,
                                       const unsigned short* __restrict__ gamma,
                                       const unsigned short* __restrict__ beta,
                                       unsigned int rows, float eps) {
    unsigned int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    const unsigned short* in = x + (size_t)row * HIDDEN;
    float v[HIDDEN / 32];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < HIDDEN / 32; ++j) {
        v[j] = vbf(in[j * 32 + lane]);
        sum += v[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    }
    float mean = sum / (float)HIDDEN;
    float square = 0.0f;
#pragma unroll
    for (int j = 0; j < HIDDEN / 32; ++j) {
        float d = v[j] - mean;
        square += d * d;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        square += __shfl_xor_sync(0xFFFFFFFFu, square, o);
    }
    float rstd = rsqrtf(square / (float)HIDDEN + eps);
    unsigned short* out = y + (size_t)row * HIDDEN;
#pragma unroll
    for (int j = 0; j < HIDDEN / 32; ++j) {
        unsigned int c = j * 32 + lane;
        out[c] = vround(vbf(gamma[c]) * (rstd * (v[j] - mean)) + vbf(beta[c]));
    }
}

// x = x + y in BF16, rounded once.
extern "C" __global__ void vision_add(unsigned short* __restrict__ x, const unsigned short* __restrict__ y,
                                      unsigned int count) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        x[i] = vround(__fadd_rn(vbf(x[i]), vbf(y[i])));
    }
}

// GELU in place, as torch computes it for BF16 in float32: with tanh (`mode` 0) or with erf (1).
extern "C" __global__ void vision_gelu(unsigned short* __restrict__ x, unsigned int count, unsigned int mode) {
    const float beta = 0.7978845608028654f;   // sqrt(2) * (2 / sqrt(pi)) * 0.5
    const float kappa = 0.044715f;
    const float alpha = 0.7071067811865476f;  // 1 / sqrt(2)
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        float v = vbf(x[i]);
        float y;
        if (mode == 0) {
            float cube = v * v * v;
            float inner = beta * (v + kappa * cube);
            y = 0.5f * v * (1.0f + tanhf(inner));
        } else {
            y = v * 0.5f * (1.0f + erff(v * alpha));
        }
        x[i] = vround(y);
    }
}

// The output of qkv for `rows` rows from `row0` -> q and k rotated, in [head][row][72], and v
// transposed, in [head][72][row]; `cap` rows in each. The rotation is that of
// apply_rotary_pos_emb_vision: q and k to float32, q cos + rotate_half(q) sin, each product and
// the sum rounded on its own, then BF16. `rotate` 0 leaves them as they are.
extern "C" __global__ void vision_split(const unsigned short* __restrict__ qkv,
                                        unsigned short* __restrict__ q, unsigned short* __restrict__ k,
                                        unsigned short* __restrict__ vt,
                                        const float* __restrict__ cosines, const float* __restrict__ sines,
                                        unsigned int row0, unsigned int rows, unsigned int cap,
                                        unsigned int rotate) {
    unsigned int head = blockIdx.y;
    unsigned int count = rows * HD;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned int r = i / HD, d = i % HD;
        unsigned int row = row0 + r;
        const unsigned short* in = qkv + (size_t)r * 3 * HIDDEN + head * HD;
        size_t to = ((size_t)head * cap + row) * HD + d;
        if (!rotate) {
            q[to] = in[d];
            k[to] = in[HIDDEN + d];
            continue;
        }
        float c = cosines[(size_t)row * ANGLES + d % ANGLES];
        float s = sines[(size_t)row * ANGLES + d % ANGLES];
        unsigned int other = d < HD / 2 ? d + HD / 2 : d - HD / 2;
        for (int which = 0; which < 2; ++which) {
            const unsigned short* src = in + which * HIDDEN;
            float x = vbf(src[d]);
            float half = vbf(src[other]);
            if (d < HD / 2) {
                half = -half;
            }
            unsigned short out = vround(__fadd_rn(__fmul_rn(x, c), __fmul_rn(half, s)));
            (which == 0 ? q : k)[to] = out;
        }
    }
    // v, with the row fastest so that the writes go together.
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned int d = i / rows, r = i % rows;
        vt[((size_t)head * HD + d) * cap + row0 + r] = qkv[(size_t)r * 3 * HIDDEN + 2 * HIDDEN + head * HD + d];
    }
}

__device__ __forceinline__ void mma16816(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma1688(float* c, const unsigned int* a, unsigned int b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
}

// Two floats -> BF16x2, round to nearest even; `lo` in the low half.
__device__ __forceinline__ unsigned int vpack(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ void copy16(void* shared, const void* global, unsigned int bytes) {
    unsigned int at = (unsigned int)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(at), "l"(global), "r"(bytes));
}

// One tile of BC keys of a head into shared memory: k as [key][72], v as [72][key]. Keys from
// `n` on read nothing and are zero.
__device__ __forceinline__ void load_tile(unsigned short* ks, unsigned short* vs, const unsigned short* kh,
                                          const unsigned short* vh, unsigned int key0, unsigned int n,
                                          unsigned int cap) {
    for (unsigned int i = threadIdx.x; i < BC * HD / 8; i += blockDim.x) {
        unsigned int row = i / (HD / 8), part = i % (HD / 8);
        unsigned int key = key0 + row;
        copy16(ks + row * HD + part * 8, kh + (size_t)key * HD + part * 8, key < n ? 16u : 0u);
    }
    for (unsigned int i = threadIdx.x; i < HD * BC / 8; i += blockDim.x) {
        unsigned int d = i / (BC / 8), part = i % (BC / 8);
        unsigned int key = key0 + part * 8;
        unsigned int valid = key >= n ? 0u : (n - key >= 8u ? 8u : n - key);
        copy16(vs + d * VSTRIDE + part * 8, vh + (size_t)d * cap + key, valid * 2u);
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

// Attention of the queries [q0, q0 + count) of every head over all n keys, without a mask, in the
// way of flash attention: scores in float32 by tensor cores, a running maximum and sum, the
// weights rounded to BF16 for the product with v, the sum of the float32 weights divides at
// the end. A query row's arithmetic is the same whichever slice it is in. `out` is
// [count][1152], its row 0 the query q0. Grid: (count / 64 rounded up, 16 heads).
extern "C" __global__ void __launch_bounds__(128) vision_attention(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ vt, unsigned short* __restrict__ out,
    unsigned int cap, unsigned int n, unsigned int q0, unsigned int count, float scale_log2) {
    __shared__ __align__(16) unsigned short ks[2][BC * HD];
    __shared__ __align__(16) unsigned short vs[2][HD * VSTRIDE];
    const unsigned int head = blockIdx.y;
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned int g = lane / 4, t = lane % 4;
    const unsigned int first = q0 + blockIdx.x * BR + warp * 16;
    const unsigned short* kh = k + (size_t)head * cap * HD;
    const unsigned short* vh = vt + (size_t)head * HD * cap;

    load_tile(ks[0], vs[0], kh, vh, 0, n, cap);

    // The warp's 16 query rows as A fragments: four steps of 16 of the head, one of 8.
    const unsigned int* r0 = (const unsigned int*)(q + ((size_t)head * cap + first + g) * HD);
    const unsigned int* r1 = (const unsigned int*)(q + ((size_t)head * cap + first + g + 8) * HD);
    unsigned int qa[4][4], qb[2];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        qa[s][0] = r0[s * 8 + t];
        qa[s][1] = r1[s * 8 + t];
        qa[s][2] = r0[s * 8 + 4 + t];
        qa[s][3] = r1[s * 8 + 4 + t];
    }
    qb[0] = r0[32 + t];
    qb[1] = r1[32 + t];

    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;
    const unsigned int tiles = (n + BC - 1) / BC;
    for (unsigned int tile = 0; tile < tiles; ++tile) {
        const unsigned int key0 = tile * BC;
        if (tile + 1 < tiles) {
            load_tile(ks[(tile + 1) & 1], vs[(tile + 1) & 1], kh, vh, key0 + BC, n, cap);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const unsigned short* kt = ks[tile & 1];
        const unsigned short* vtile = vs[tile & 1];

        float s[BC / 8][4];
#pragma unroll
        for (int j = 0; j < BC / 8; ++j) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
            const unsigned int* kr = (const unsigned int*)(kt + (j * 8 + g) * HD);
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                mma16816(s[j], qa[step], kr[step * 8 + t], kr[step * 8 + 4 + t]);
            }
            mma1688(s[j], qb, kr[32 + t]);
        }
        if (key0 + BC > n) {
#pragma unroll
            for (int j = 0; j < BC / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (key0 + j * 8 + t * 2 + (e & 1) >= n) {
                        s[j][e] = NEG_INF;
                    }
                }
            }
        }
        float x0 = m0, x1 = m1;
#pragma unroll
        for (int j = 0; j < BC / 8; ++j) {
            x0 = fmaxf(x0, fmaxf(s[j][0], s[j][1]));
            x1 = fmaxf(x1, fmaxf(s[j][2], s[j][3]));
        }
        x0 = fmaxf(x0, __shfl_xor_sync(0xFFFFFFFFu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xFFFFFFFFu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xFFFFFFFFu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xFFFFFFFFu, x1, 2));
        const float a0 = exp2f((m0 - x0) * scale_log2), a1 = exp2f((m1 - x1) * scale_log2);
        m0 = x0;
        m1 = x1;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            o[j][0] *= a0;
            o[j][1] *= a0;
            o[j][2] *= a1;
            o[j][3] *= a1;
        }
        const float b0 = x0 * scale_log2, b1 = x1 * scale_log2;
#pragma unroll
        for (int j = 0; j < BC / 8; ++j) {
            s[j][0] = exp2f(s[j][0] * scale_log2 - b0);
            s[j][1] = exp2f(s[j][1] * scale_log2 - b0);
            s[j][2] = exp2f(s[j][2] * scale_log2 - b1);
            s[j][3] = exp2f(s[j][3] * scale_log2 - b1);
            l0 += s[j][0] + s[j][1];
            l1 += s[j][2] + s[j][3];
        }
#pragma unroll
        for (int kk = 0; kk < BC / 16; ++kk) {
            unsigned int pa[4];
            pa[0] = vpack(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = vpack(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = vpack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = vpack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                const unsigned int* vr = (const unsigned int*)(vtile + (j * 8 + g) * VSTRIDE);
                mma16816(o[j], pa, vr[kk * 8 + t], vr[kk * 8 + 4 + t]);
            }
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const unsigned int end = q0 + count < n ? q0 + count : n;
    const unsigned int row0 = first + g, row1 = first + g + 8;
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) {
        const unsigned int col = head * HD + j * 8 + t * 2;
        if (row0 < end) {
            *(unsigned int*)(out + (size_t)(row0 - q0) * HIDDEN + col) = vpack(o[j][0] * i0, o[j][1] * i0);
        }
        if (row1 < end) {
            *(unsigned int*)(out + (size_t)(row1 - q0) * HIDDEN + col) = vpack(o[j][2] * i1, o[j][3] * i1);
        }
    }
}
