//! Header-free CUDA C++ kernels for PLE FP8->BF16 scaling and FP8 block-128x128 MoE ops.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use cudarc::nvrtc::Ptx;
use rllm_cuda::compile_cuda_source;

use crate::Result;

/// Compiles `RUNTIME_CUDA_SRC` at most once per `(major, minor)` compute capability in this process.
pub(crate) fn runtime_ptx(cc: (i32, i32)) -> Result<Ptx> {
    static CACHE: OnceLock<Mutex<HashMap<(i32, i32), Ptx>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(ptx) = cache.lock().expect("ptx cache lock").get(&cc).cloned() {
        return Ok(ptx);
    }
    let ptx = compile_cuda_source(RUNTIME_CUDA_SRC, cc)?;
    cache
        .lock()
        .expect("ptx cache lock")
        .insert(cc, ptx.clone());
    Ok(ptx)
}

pub const RUNTIME_CUDA_SRC: &str = r#"
// What one decode step works on: up to 16 rows, in groups of consecutive positions of one
// session. `crate::step` fills it. A kernel that reads it needs no address of any session, so
// one recorded graph serves them all. Every row gets the arithmetic it would get alone.
struct StepRows {
    unsigned int id[16];
    int past[16];          // position of the row in its session
    int first[16];         // first row of each group
    int count[16];         // rows of each group, 0 when there is no such group
    int group[16];         // the group of each row
    unsigned int min_p[16]; // whether to collect the tokens that pass min-p
    float temperature[16];
    float ln_min_p[16];
    unsigned short cos[16][64];
    unsigned short sin[16][64];
};

__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16_rne(float x) {
    unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((bits >> 16) | 0x0040u);
    }
    unsigned int rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ float decode_e4m3_raw(unsigned int b) {
    unsigned int sign = (b & 0x80u) << 24;
    unsigned int exp = (b >> 3) & 0x0Fu;
    unsigned int mant = b & 0x07u;
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        unsigned int shift = (unsigned int)__clz((int)mant) - 29u;
        unsigned int norm_mant = (mant << (shift + 21u)) & 0x007FFFFFu;
        unsigned int f32_exp = (120u - shift) << 23;
        return __uint_as_float(sign | f32_exp | norm_mant);
    }
    unsigned int f32_exp = (exp + 120u) << 23;
    unsigned int f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

__device__ __forceinline__ unsigned char f32_to_e4m3fn_rne(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80u);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned char)(sign | 0x7Fu);
    }
    float abs_x = __uint_as_float(bits & 0x7FFFFFFFu);
    if (abs_x >= 448.0f) {
        return (unsigned char)(sign | 0x7Eu);
    }
    if (abs_x < 0.015625f) {
        unsigned int rounded = __float_as_uint(abs_x + 16384.0f) & 0xFFu;
        return (unsigned char)(sign | (unsigned char)rounded);
    }
    unsigned int abs_bits = __float_as_uint(abs_x);
    unsigned int rounding_bias = 0x7FFFFu + ((abs_bits >> 20) & 1u);
    unsigned int rounded = abs_bits + rounding_bias;
    int exp32 = (int)((rounded >> 23) & 0xFFu) - 127;
    unsigned char e4 = (unsigned char)(exp32 + 7);
    unsigned char m3 = (unsigned char)((rounded >> 20) & 0x07u);
    return (unsigned char)(sign | (e4 << 3) | m3);
}

// Decodes staged FP8 E4M3 PLE rows and multiplies by the global BF16 weight_scale,
// matching `rows.to(torch.bfloat16) * weight_scale`.
extern "C" __global__ void ple_fp8_scale_to_bf16(
    const unsigned char* __restrict__ raw_fp8,
    unsigned short* __restrict__ out_bf16,
    unsigned short weight_scale_bf16,
    unsigned long long count
) {
    __shared__ float lut[256];
    if (threadIdx.x < 256u) {
        lut[threadIdx.x] = decode_e4m3_raw(threadIdx.x);
    }
    __syncthreads();

    float scale = bf16_to_f32(weight_scale_bf16);
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count;
         i += stride) {
        out_bf16[i] = f32_to_bf16_rne(lut[raw_fp8[i]] * scale);
    }
}

// 8-warp barrier-free dynamic activation quantization to OCP FP8 E4M3.
// Grid = (cdiv(M * num_kb, 8), 1, 1), Block = (256, 1, 1).
extern "C" __global__ void quantize_act_fp8_block128(
    const unsigned short* __restrict__ x_bf16,
    unsigned char* __restrict__ x_fp8,
    float* __restrict__ act_scales,
    unsigned int total_blocks
) {
    unsigned int blk = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long off = (unsigned long long)blk * 128ull + (unsigned long long)lane * 4u;

    uint2 xv = *(const uint2*)(x_bf16 + off);
    float v0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu));
    float v1 = bf16_to_f32((unsigned short)(xv.x >> 16));
    float v2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu));
    float v3 = bf16_to_f32((unsigned short)(xv.y >> 16));
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    // Match the reference reciprocal multiply at E4M3 rounding boundaries.
    float block_scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    if (lane == 0u) {
        act_scales[blk] = block_scale;
    }
    unsigned int b0 = f32_to_e4m3fn_rne(fminf(fmaxf(v0 / block_scale, -448.0f), 448.0f));
    unsigned int b1 = f32_to_e4m3fn_rne(fminf(fmaxf(v1 / block_scale, -448.0f), 448.0f));
    unsigned int b2 = f32_to_e4m3fn_rne(fminf(fmaxf(v2 / block_scale, -448.0f), 448.0f));
    unsigned int b3 = f32_to_e4m3fn_rne(fminf(fmaxf(v3 / block_scale, -448.0f), 448.0f));
    *(unsigned int*)(x_fp8 + off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

#if __CUDA_ARCH__ >= 890
// Every finite E4M3 value is exactly representable in FP16. Use hardware
// unpacking but keep each product and the reference reduction in FP32.
__device__ __forceinline__ float2 unpack_e4m3(unsigned short bits) {
    unsigned int halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(bits));
    float2 v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v.x) : "h"((unsigned short)halves));
    asm("cvt.f32.f16 %0, %1;" : "=f"(v.y) : "h"((unsigned short)(halves >> 16)));
    return v;
}
#endif

__device__ __forceinline__ float fp8_dot_4_word(
    const float* __restrict__ lut,
    unsigned int x4,
    unsigned int w4
) {
    float dot = 0.0f;
#if __CUDA_ARCH__ >= 890
    float2 xl = unpack_e4m3(x4), xh = unpack_e4m3(x4 >> 16);
    float2 wl = unpack_e4m3(w4), wh = unpack_e4m3(w4 >> 16);
    dot += xl.x * wl.x;
    dot += xl.y * wl.y;
    dot += xh.x * wh.x;
    dot += xh.y * wh.y;
#else
    dot += lut[x4 & 0xFFu] * lut[w4 & 0xFFu];
    dot += lut[(x4 >> 8) & 0xFFu] * lut[(w4 >> 8) & 0xFFu];
    dot += lut[(x4 >> 16) & 0xFFu] * lut[(w4 >> 16) & 0xFFu];
    dot += lut[(x4 >> 24) & 0xFFu] * lut[(w4 >> 24) & 0xFFu];
#endif
    return dot;
}

__device__ __forceinline__ float fp8_dot_16_u4(
    const float* __restrict__ lut,
    uint4 xv,
    uint4 wv
) {
    float d0 = fp8_dot_4_word(lut, xv.x, wv.x);
    float d1 = fp8_dot_4_word(lut, xv.y, wv.y);
    float d2 = fp8_dot_4_word(lut, xv.z, wv.z);
    float d3 = fp8_dot_4_word(lut, xv.w, wv.w);
    return (d0 + d1) + (d2 + d3);
}

__device__ __forceinline__ unsigned short bf16_swiglu(float gval, float uval) {
    float g = bf16_to_f32(f32_to_bf16_rne(gval));
    float u = bf16_to_f32(f32_to_bf16_rne(uval));
    float silu_g = bf16_to_f32(f32_to_bf16_rne(g / (1.0f + expf(-g))));
    return f32_to_bf16_rne(silu_g * u);
}

__device__ __forceinline__ void stage_fp8_row(
    const unsigned char* __restrict__ x_row,
    const float* __restrict__ x_scales,
    unsigned char* __restrict__ sx,
    float* __restrict__ s_xscales,
    unsigned int k_dim,
    unsigned int num_kb
) {
    const unsigned int* x_words = (const unsigned int*)x_row;
    unsigned int* sx_words = (unsigned int*)sx;
    unsigned int k_words = k_dim >> 2;
    for (unsigned int idx = threadIdx.x; idx < k_words; idx += blockDim.x) {
        sx_words[idx] = x_words[idx];
    }
    for (unsigned int kb = threadIdx.x; kb < num_kb; kb += blockDim.x) {
        s_xscales[kb] = x_scales[kb];
    }
}

// Single-weight FP8 block-128x128 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T in BF16.
// Grid = (M, cdiv(N, 32), 1), Block = (256, 1, 1) (8 warps, 4 prefetched output elements per warp).
extern "C" __global__ void fp8_block128_gemm_bf16(
    const unsigned char* __restrict__ x_fp8,
    const float* __restrict__ act_scales,
    const unsigned char* __restrict__ w_fp8,
    const float* __restrict__ w_scale_inv,
    unsigned short* __restrict__ y_bf16,
    unsigned int n_dim,
    unsigned int k_dim
) {
#if __CUDA_ARCH__ >= 890
    const float* lut = nullptr;
#else
    __shared__ float lut[256];
    lut[threadIdx.x] = decode_e4m3_raw(threadIdx.x);
#endif
    extern __shared__ unsigned char smem[];
    unsigned int num_kb = k_dim >> 7;
    float* s_xscales = (float*)smem;
    unsigned char* sx = smem + num_kb * 4u;

    unsigned int m = blockIdx.x;
    stage_fp8_row(
        x_fp8 + (unsigned long long)m * k_dim,
        act_scales + (unsigned long long)m * num_kb,
        sx,
        s_xscales,
        k_dim,
        num_kb
    );
    __syncthreads();

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_base = blockIdx.y * 32u + warp_id * 4u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 4
    for (unsigned int kb = 0; kb < num_kb; ++kb) {
        unsigned int base = (kb << 7) + (lane << 2);
        unsigned int x4 = *(const unsigned int*)(sx + base);
        float xs = s_xscales[kb];
        float ws = (n_base < n_dim) ? w_scale_inv[(unsigned long long)(n_base >> 7) * num_kb + kb] : 0.0f;
        unsigned int w4[4];
        #pragma unroll
        for (unsigned int r = 0; r < 4u; ++r) {
            unsigned int n = n_base + r;
            w4[r] = (n < n_dim) ? *(const unsigned int*)(w_fp8 + (unsigned long long)n * k_dim + base) : 0u;
        }
        #pragma unroll
        for (unsigned int r = 0; r < 4u; ++r) {
            unsigned int n = n_base + r;
            float sum = warp_sum((n < n_dim) ? fp8_dot_4_word(lut, x4, w4[r]) : 0.0f);
            if (lane == 0u && n < n_dim) {
                acc[r] = __fmaf_rn(__fmul_rn(sum, xs), ws, acc[r]);
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned int r = 0; r < 4u; ++r) {
            unsigned int n = n_base + r;
            if (n < n_dim) {
                y_bf16[(unsigned long long)m * n_dim + n] = f32_to_bf16_rne(acc[r]);
            }
        }
    }
}

// Pointer-table routed FP8 block-128x128 GEMM:
// Row `s` selects expert `e = expert_ids[s]` from `w_ptrs[e]` / `ws_ptrs[e]`.
// Grid = (S, cdiv(N, 32), 1), Block = (256, 1, 1) (8 warps, 4 prefetched output elements per warp).
extern "C" __global__ void fp8_block128_batched_expert_gemm_bf16(
    const unsigned char* __restrict__ x_fp8,
    const float* __restrict__ act_scales,
    const unsigned long long* __restrict__ w_ptrs,
    const unsigned long long* __restrict__ ws_ptrs,
    const int* __restrict__ expert_ids,
    unsigned short* __restrict__ y_bf16,
    unsigned int n_dim,
    unsigned int k_dim,
    unsigned int repeat
) {
#if __CUDA_ARCH__ >= 890
    const float* lut = nullptr;
#else
    __shared__ float lut[256];
    lut[threadIdx.x] = decode_e4m3_raw(threadIdx.x);
#endif
    extern __shared__ unsigned char smem[];
    unsigned int num_kb = k_dim >> 7;
    float* s_xscales = (float*)smem;
    unsigned char* sx = smem + num_kb * 4u;

    unsigned int s = blockIdx.x;
    unsigned int tok = s / repeat;
    stage_fp8_row(
        x_fp8 + (unsigned long long)tok * k_dim,
        act_scales + (unsigned long long)tok * num_kb,
        sx,
        s_xscales,
        k_dim,
        num_kb
    );
    __syncthreads();

    int e = expert_ids[s];
    const unsigned char* w_base = (const unsigned char*)w_ptrs[e];
    const float* ws_base = (const float*)ws_ptrs[e];

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_base = blockIdx.y * 32u + warp_id * 4u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 4
    for (unsigned int kb = 0; kb < num_kb; ++kb) {
        unsigned int base = (kb << 7) + (lane << 2);
        unsigned int x4 = *(const unsigned int*)(sx + base);
        float xs = s_xscales[kb];
        float ws = (n_base < n_dim) ? ws_base[(unsigned long long)(n_base >> 7) * num_kb + kb] : 0.0f;
        unsigned int w4[4];
        #pragma unroll
        for (unsigned int r = 0; r < 4u; ++r) {
            unsigned int n = n_base + r;
            w4[r] = (n < n_dim) ? *(const unsigned int*)(w_base + (unsigned long long)n * k_dim + base) : 0u;
        }
        #pragma unroll
        for (unsigned int r = 0; r < 4u; ++r) {
            unsigned int n = n_base + r;
            float sum = warp_sum((n < n_dim) ? fp8_dot_4_word(lut, x4, w4[r]) : 0.0f);
            if (lane == 0u && n < n_dim) {
                acc[r] = __fmaf_rn(__fmul_rn(sum, xs), ws, acc[r]);
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned int r = 0; r < 4u; ++r) {
            unsigned int n = n_base + r;
            if (n < n_dim) {
                y_bf16[(unsigned long long)s * n_dim + n] = f32_to_bf16_rne(acc[r]);
            }
        }
    }
}

// Fused routed gate_proj + up_proj + SwiGLU in BF16, staging `x_row` once in shared memory.
// Grid = (S, cdiv(N, 8), 1), Block = (128, 1, 1) (4 warps, 2 prefetched cols per warp -> full GPU occupancy at M=1).
extern "C" __global__ void fp8_routed_gate_up_swiglu_bf16(
    const unsigned char* __restrict__ x_fp8,
    const float* __restrict__ act_scales,
    const unsigned long long* __restrict__ gate_w_ptrs,
    const unsigned long long* __restrict__ gate_ws_ptrs,
    const unsigned long long* __restrict__ up_w_ptrs,
    const unsigned long long* __restrict__ up_ws_ptrs,
    const int* __restrict__ expert_ids,
    unsigned short* __restrict__ mid_bf16,
    unsigned int n_dim,
    unsigned int k_dim,
    unsigned int repeat
) {
#if __CUDA_ARCH__ >= 890
    const float* lut = nullptr;
#else
    __shared__ float lut[256];
    for (unsigned int i = threadIdx.x; i < 256u; i += blockDim.x) {
        lut[i] = decode_e4m3_raw(i);
    }
#endif
    extern __shared__ unsigned char smem[];
    unsigned int num_kb = k_dim >> 7;
    float* s_xscales = (float*)smem;
    unsigned char* sx = smem + num_kb * 4u;

    unsigned int s = blockIdx.x;
    unsigned int tok = s / repeat;
    stage_fp8_row(
        x_fp8 + (unsigned long long)tok * k_dim,
        act_scales + (unsigned long long)tok * num_kb,
        sx,
        s_xscales,
        k_dim,
        num_kb
    );
    __syncthreads();

    int e = expert_ids[s];
    const unsigned char* gw_base = (const unsigned char*)gate_w_ptrs[e];
    const float* gws_base = (const float*)gate_ws_ptrs[e];
    const unsigned char* uw_base = (const unsigned char*)up_w_ptrs[e];
    const float* uws_base = (const float*)up_ws_ptrs[e];

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_base = blockIdx.y * 8u + warp_id * 2u;
    float g_acc[2] = {0.0f, 0.0f};
    float u_acc[2] = {0.0f, 0.0f};

    #pragma unroll 4
    for (unsigned int kb = 0; kb < num_kb; ++kb) {
        unsigned int base = (kb << 7) + (lane << 2);
        unsigned int x4 = *(const unsigned int*)(sx + base);
        float xs = s_xscales[kb];
        unsigned long long sc_idx = (unsigned long long)(n_base >> 7) * num_kb + kb;
        float gws = (n_base < n_dim) ? gws_base[sc_idx] : 0.0f;
        float uws = (n_base < n_dim) ? uws_base[sc_idx] : 0.0f;
        unsigned int gw4[2], uw4[2];
        #pragma unroll
        for (unsigned int r = 0; r < 2u; ++r) {
            unsigned int n = n_base + r;
            unsigned long long woff = (unsigned long long)n * k_dim + base;
            gw4[r] = (n < n_dim) ? *(const unsigned int*)(gw_base + woff) : 0u;
            uw4[r] = (n < n_dim) ? *(const unsigned int*)(uw_base + woff) : 0u;
        }
        #pragma unroll
        for (unsigned int r = 0; r < 2u; ++r) {
            unsigned int n = n_base + r;
            bool valid = (n < n_dim);
            float g_sum = warp_sum(valid ? fp8_dot_4_word(lut, x4, gw4[r]) : 0.0f);
            float u_sum = warp_sum(valid ? fp8_dot_4_word(lut, x4, uw4[r]) : 0.0f);
            if (lane == 0u && valid) {
                g_acc[r] = __fmaf_rn(__fmul_rn(g_sum, xs), gws, g_acc[r]);
                u_acc[r] = __fmaf_rn(__fmul_rn(u_sum, xs), uws, u_acc[r]);
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (unsigned int r = 0; r < 2u; ++r) {
            unsigned int n = n_base + r;
            if (n < n_dim) {
                mid_bf16[(unsigned long long)s * n_dim + n] = bf16_swiglu(g_acc[r], u_acc[r]);
            }
        }
    }
}

// Fast M=1 routed gate_proj + up_proj + SwiGLU using 8-lane sub-warps & 128-bit uint4 (LDG.E.128) loads.
// Grid = (S, cdiv(N, 16), 1), Block = (128, 1, 1) (16 sub-warps of 8 lanes -> 1 row/sub-warp, zero shuffles in kb loop).
extern "C" __global__ void fp8_m1_gate_up_swiglu_bf16(
    const unsigned char* __restrict__ x_fp8,
    const float* __restrict__ act_scales,
    const unsigned long long* __restrict__ gate_w_ptrs,
    const unsigned long long* __restrict__ gate_ws_ptrs,
    const unsigned long long* __restrict__ up_w_ptrs,
    const unsigned long long* __restrict__ up_ws_ptrs,
    const int* __restrict__ expert_ids,
    unsigned short* __restrict__ mid_bf16,
    unsigned int n_dim,
    unsigned int k_dim,
    unsigned int repeat
) {
#if __CUDA_ARCH__ >= 890
    const float* lut = nullptr;
#else
    __shared__ float lut[256];
    for (unsigned int i = threadIdx.x; i < 256u; i += blockDim.x) {
        lut[i] = decode_e4m3_raw(i);
    }
#endif
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* sx = smem;
    float* s_xscales = (float*)(smem + k_dim);
    unsigned int num_kb = k_dim >> 7;

    unsigned int s = blockIdx.x;
    unsigned int tok = s / repeat;
    stage_fp8_row(
        x_fp8 + (unsigned long long)tok * k_dim,
        act_scales + (unsigned long long)tok * num_kb,
        sx,
        s_xscales,
        k_dim,
        num_kb
    );
    __syncthreads();

    int e = expert_ids[s];
    const unsigned char* gw_base = (const unsigned char*)gate_w_ptrs[e];
    const float* gws_base = (const float*)gate_ws_ptrs[e];
    const unsigned char* uw_base = (const unsigned char*)up_w_ptrs[e];
    const float* uws_base = (const float*)up_ws_ptrs[e];

    unsigned int sub = threadIdx.x & 7u;
    unsigned int n = blockIdx.y * 16u + (threadIdx.x >> 3);
    bool valid = (n < n_dim);
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if (valid) {
        unsigned long long w_row_off = (unsigned long long)n * k_dim;
        unsigned long long sc_row_off = (unsigned long long)(n >> 7) * num_kb;
        if (k_dim == 2048u) {
            #pragma unroll 8
            for (unsigned int kb = 0u; kb < 16u; ++kb) {
                unsigned int base = (kb << 7) + (sub << 4);
                uint4 xv = *(const uint4*)(sx + base);
                uint4 gwv = *(const uint4*)(gw_base + w_row_off + base);
                uint4 uwv = *(const uint4*)(uw_base + w_row_off + base);
                float xs = s_xscales[kb];
                float gws = gws_base[sc_row_off + kb];
                float uws = uws_base[sc_row_off + kb];
                g_acc = __fmaf_rn(fp8_dot_16_u4(lut, xv, gwv), __fmul_rn(xs, gws), g_acc);
                u_acc = __fmaf_rn(fp8_dot_16_u4(lut, xv, uwv), __fmul_rn(xs, uws), u_acc);
            }
        } else {
            #pragma unroll 4
            for (unsigned int kb = 0u; kb < num_kb; ++kb) {
                unsigned int base = (kb << 7) + (sub << 4);
                uint4 xv = *(const uint4*)(sx + base);
                uint4 gwv = *(const uint4*)(gw_base + w_row_off + base);
                uint4 uwv = *(const uint4*)(uw_base + w_row_off + base);
                float xs = s_xscales[kb];
                float gws = gws_base[sc_row_off + kb];
                float uws = uws_base[sc_row_off + kb];
                g_acc = __fmaf_rn(fp8_dot_16_u4(lut, xv, gwv), __fmul_rn(xs, gws), g_acc);
                u_acc = __fmaf_rn(fp8_dot_16_u4(lut, xv, uwv), __fmul_rn(xs, uws), u_acc);
            }
        }
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (sub == 0u && valid) {
        mid_bf16[(unsigned long long)s * n_dim + n] = bf16_swiglu(g_acc, u_acc);
    }
}

// Fast M=1 routed down_proj using 8-lane sub-warps (2 output rows/sub-warp) & 128-bit uint4 (LDG.E.128) loads.
// Grid = (S, cdiv(N, 32), 1), Block = (128, 1, 1).
extern "C" __global__ void fp8_m1_down_bf16(
    const unsigned char* __restrict__ x_fp8,
    const float* __restrict__ act_scales,
    const unsigned long long* __restrict__ w_ptrs,
    const unsigned long long* __restrict__ ws_ptrs,
    const int* __restrict__ expert_ids,
    unsigned short* __restrict__ y_bf16,
    unsigned int n_dim,
    unsigned int k_dim,
    unsigned int repeat
) {
#if __CUDA_ARCH__ >= 890
    const float* lut = nullptr;
#else
    __shared__ float lut[256];
    for (unsigned int i = threadIdx.x; i < 256u; i += blockDim.x) {
        lut[i] = decode_e4m3_raw(i);
    }
#endif
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* sx = smem;
    float* s_xscales = (float*)(smem + k_dim);
    unsigned int num_kb = k_dim >> 7;

    unsigned int s = blockIdx.x;
    unsigned int tok = s / repeat;
    stage_fp8_row(
        x_fp8 + (unsigned long long)tok * k_dim,
        act_scales + (unsigned long long)tok * num_kb,
        sx,
        s_xscales,
        k_dim,
        num_kb
    );
    __syncthreads();

    int e = expert_ids[s];
    const unsigned char* w_base = (const unsigned char*)w_ptrs[e];
    const float* ws_base = (const float*)ws_ptrs[e];

    unsigned int sub = threadIdx.x & 7u;
    unsigned int n_base = blockIdx.y * 32u + (threadIdx.x >> 3) * 2u;
    unsigned int n0 = n_base;
    unsigned int n1 = n_base + 1u;
    bool v0 = (n0 < n_dim);
    bool v1 = (n1 < n_dim);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (v0) {
        unsigned long long sc_row_off = (unsigned long long)(n_base >> 7) * num_kb;
        unsigned long long w_off0 = (unsigned long long)n0 * k_dim;
        unsigned long long w_off1 = (unsigned long long)n1 * k_dim;
        if (k_dim == 512u) {
            #pragma unroll
            for (unsigned int kb = 0u; kb < 4u; ++kb) {
                unsigned int base = (kb << 7) + (sub << 4);
                uint4 xv = *(const uint4*)(sx + base);
                float xs = s_xscales[kb];
                float ws = ws_base[sc_row_off + kb];
                float sc = __fmul_rn(xs, ws);
                uint4 wv0 = *(const uint4*)(w_base + w_off0 + base);
                acc0 = __fmaf_rn(fp8_dot_16_u4(lut, xv, wv0), sc, acc0);
                if (v1) {
                    uint4 wv1 = *(const uint4*)(w_base + w_off1 + base);
                    acc1 = __fmaf_rn(fp8_dot_16_u4(lut, xv, wv1), sc, acc1);
                }
            }
        } else {
            #pragma unroll 4
            for (unsigned int kb = 0u; kb < num_kb; ++kb) {
                unsigned int base = (kb << 7) + (sub << 4);
                uint4 xv = *(const uint4*)(sx + base);
                float xs = s_xscales[kb];
                float ws = ws_base[sc_row_off + kb];
                float sc = __fmul_rn(xs, ws);
                uint4 wv0 = *(const uint4*)(w_base + w_off0 + base);
                acc0 = __fmaf_rn(fp8_dot_16_u4(lut, xv, wv0), sc, acc0);
                if (v1) {
                    uint4 wv1 = *(const uint4*)(w_base + w_off1 + base);
                    acc1 = __fmaf_rn(fp8_dot_16_u4(lut, xv, wv1), sc, acc1);
                }
            }
        }
    }
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 4);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1);
    if (sub == 0u) {
        if (v0) y_bf16[(unsigned long long)s * n_dim + n0] = f32_to_bf16_rne(acc0);
        if (v1) y_bf16[(unsigned long long)s * n_dim + n1] = f32_to_bf16_rne(acc1);
    }
}

__device__ __forceinline__ float amax_bf16_u4(uint4 u) {
    float a0 = fmaxf(fabsf(bf16_to_f32((unsigned short)(u.x & 0xFFFFu))), fabsf(bf16_to_f32((unsigned short)(u.x >> 16))));
    float a1 = fmaxf(fabsf(bf16_to_f32((unsigned short)(u.y & 0xFFFFu))), fabsf(bf16_to_f32((unsigned short)(u.y >> 16))));
    float a2 = fmaxf(fabsf(bf16_to_f32((unsigned short)(u.z & 0xFFFFu))), fabsf(bf16_to_f32((unsigned short)(u.z >> 16))));
    float a3 = fmaxf(fabsf(bf16_to_f32((unsigned short)(u.w & 0xFFFFu))), fabsf(bf16_to_f32((unsigned short)(u.w >> 16))));
    return fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
}

__device__ __forceinline__ unsigned int quantize_pack4_u2(
    unsigned int packed2_lo,
    unsigned int packed2_hi,
    float block_scale
) {
    float v0 = bf16_to_f32((unsigned short)(packed2_lo & 0xFFFFu));
    float v1 = bf16_to_f32((unsigned short)(packed2_lo >> 16));
    float v2 = bf16_to_f32((unsigned short)(packed2_hi & 0xFFFFu));
    float v3 = bf16_to_f32((unsigned short)(packed2_hi >> 16));
    // Match `quantize_act_fp8_block128` (`v / block_scale`) at exact E4M3 rounding boundaries.
    unsigned int b0 = f32_to_e4m3fn_rne(fminf(fmaxf(v0 / block_scale, -448.0f), 448.0f));
    unsigned int b1 = f32_to_e4m3fn_rne(fminf(fmaxf(v1 / block_scale, -448.0f), 448.0f));
    unsigned int b2 = f32_to_e4m3fn_rne(fminf(fmaxf(v2 / block_scale, -448.0f), 448.0f));
    unsigned int b3 = f32_to_e4m3fn_rne(fminf(fmaxf(v3 / block_scale, -448.0f), 448.0f));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Group routed (token, top_k) slots into 64-row tiles per expert (`0..255`), ordered 2-bucket LPT (>32 rows first, then 1..32).
// Writes `tile_meta[0..2] = {0, 0, total_tiles}`. Grid = (1, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void moe_group_slots_256(
    const int* __restrict__ ids,
    unsigned int s,
    int* __restrict__ tile_meta,
    int* __restrict__ sorted_slots,
    int* __restrict__ tile_desc
) {
    __shared__ int counts[256], offsets[256], cursors[256];
    __shared__ int w_tot[8], wb_tot[8], ws_tot[8];
    unsigned int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();

    for (unsigned int i = tid; i < s; i += 256u) {
        atomicAdd(&counts[ids[i]], 1);
    }
    __syncthreads();

    int c = counts[tid];
    int full64 = c >> 6;
    int rem = c & 63;
    int t_big = full64 + (rem > 32 ? 1 : 0);
    int t_small = (rem > 0 && rem <= 32) ? 1 : 0;
    int ic = c, ib = t_big, is = t_small;
    unsigned int warp = tid >> 5, lane = tid & 31u;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int pc = __shfl_up_sync(0xFFFFFFFFu, ic, off);
        int pb = __shfl_up_sync(0xFFFFFFFFu, ib, off);
        int ps = __shfl_up_sync(0xFFFFFFFFu, is, off);
        if (lane >= (unsigned int)off) {
            ic += pc;
            ib += pb;
            is += ps;
        }
    }
    if (lane == 31u) {
        w_tot[warp] = ic;
        wb_tot[warp] = ib;
        ws_tot[warp] = is;
    }
    __syncthreads();

    int wc = 0, wb = 0, ws = 0;
    for (unsigned int w = 0; w < warp; ++w) {
        wc += w_tot[w];
        wb += wb_tot[w];
        ws += ws_tot[w];
    }
    int total_big = 0, total_small = 0;
    #pragma unroll
    for (unsigned int w = 0; w < 8u; ++w) {
        total_big += wb_tot[w];
        total_small += ws_tot[w];
    }
    int o0 = wc + ic - c;
    int b0 = wb + ib - t_big;
    int s0 = total_big + ws + is - t_small;
    offsets[tid] = o0;
    cursors[tid] = o0;
    __syncthreads();

    for (unsigned int i = tid; i < s; i += 256u) {
        int e = ids[i];
        int dst = atomicAdd(&cursors[e], 1);
        sorted_slots[dst] = (int)i;
    }

    for (int k = 0; k < t_big; ++k) {
        int rstart = o0 + (k << 6);
        int rcnt = min(64, c - (k << 6));
        int idx = (b0 + k) * 4;
        tile_desc[idx + 0] = (int)tid;
        tile_desc[idx + 1] = rstart;
        tile_desc[idx + 2] = rcnt;
        tile_desc[idx + 3] = 0;
    }
    if (t_small != 0) {
        int rstart = o0 + (t_big << 6);
        int idx = s0 * 4;
        tile_desc[idx + 0] = (int)tid;
        tile_desc[idx + 1] = rstart;
        tile_desc[idx + 2] = rem;
        tile_desc[idx + 3] = 0;
    }
    int total_tiles = total_big + total_small;
    if (tid == 0u) {
        tile_meta[0] = 0;
        tile_meta[1] = 0;
        tile_meta[2] = total_tiles;
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void moe_cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    unsigned int smem_addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void moe_cp_async_ca_16_or_zero(
    void* smem_ptr, const void* glob_ptr, int src_size
) {
    unsigned int smem_addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(glob_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void moe_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

__device__ __forceinline__ void moe_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n");
}

__device__ __forceinline__ void moe_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n");
}

__device__ __forceinline__ void moe_ldmatrix_x2_b16(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr
) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void moe_ldmatrix_x4_b16(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, const void* smem_ptr
) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}
#endif

// 64x128 Grouped Tensor Core m16n8k32 gate_proj + up_proj + SwiGLU + fused block-128 FP8 quant.
// Double-buffered `s_a[2][64][128]` (16 KiB dynamic smem) + `s_ascale[2][64]` (total 49,920 B/CTA -> 2 CTAs/SM).
// Persistent work-stealing over `(tile_idx, n_blk)` in tile-fastest order (`Grid = (persistent_ctas, 1, 1)`).
extern "C" __global__ __launch_bounds__(256, 2) void fp8_grouped_gate_up_swiglu_quant_mma(
    const unsigned char* __restrict__ x_fp8,
    const float* __restrict__ act_scales,
    const unsigned long long* __restrict__ gate_w_ptrs,
    const unsigned long long* __restrict__ gate_ws_ptrs,
    const unsigned long long* __restrict__ up_w_ptrs,
    const unsigned long long* __restrict__ up_ws_ptrs,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_desc,
    int* __restrict__ tile_meta,
    unsigned char* __restrict__ mid_fp8,
    float* __restrict__ mid_scales,
    unsigned int n_dim,
    unsigned int k_dim,
    unsigned int repeat
) {
#if __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) unsigned char smem_dyn[];
    unsigned char (*s_a)[64][128] = (unsigned char (*)[64][128])smem_dyn;
    __shared__ __align__(16) unsigned int s_tok[64];
    __shared__ __align__(16) float s_ascale[2][64];
    __shared__ __align__(16) unsigned char s_gw[128][128];
    __shared__ __align__(16) unsigned char s_uw[128][128];
    __shared__ int s_job;
    unsigned short (*s_mid)[128] = (unsigned short (*)[128])s_gw;

    int total_tiles = tile_meta[2];
    unsigned int num_nb = n_dim >> 7;
    int total_jobs = total_tiles * (int)num_nb;
    unsigned int tid = threadIdx.x;
    unsigned int num_kb = k_dim >> 7;
    unsigned int warp_id = tid >> 5, lane = tid & 31u;
    unsigned int warp_m = warp_id >> 2, warp_n = warp_id & 3u;
    int g = (int)(lane >> 2), t = (int)(lane & 3u);
    unsigned int r_grp = tid >> 3, cu = tid & 7u;
    unsigned int q_sub = tid & 7u;
    unsigned int col_off = q_sub * 16u;

    for (;;) {
        if (tid == 0u) {
            s_job = atomicAdd(&tile_meta[0], 1);
        }
        __syncthreads();
        int job = s_job;
        if (job >= total_jobs) break;
        int tile_idx = job % total_tiles;
        unsigned int n_blk = (unsigned int)(job / total_tiles);
        int e = tile_desc[tile_idx * 4 + 0];
        int row_start = tile_desc[tile_idx * 4 + 1];
        int row_count = tile_desc[tile_idx * 4 + 2];

        if (tid < 64u) {
            unsigned int tok = (tid < (unsigned int)row_count) ? ((unsigned int)sorted_slots[row_start + (int)tid] / repeat) : 0u;
            s_tok[tid] = tok;
            s_ascale[0][tid] = (tid < (unsigned int)row_count)
                ? act_scales[(unsigned long long)tok * num_kb]
                : 0.f;
        }
        __syncthreads();

        unsigned int n_blk_base = n_blk * 128u;
        bool warp_active = ((int)(warp_m * 32u) < row_count);
        float g_acc[2][4][4] = {};
        float u_acc[2][4][4] = {};

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned int r = (unsigned int)(s * 32) + r_grp;
            int src_sz = (r < (unsigned int)row_count) ? 16 : 0;
            moe_cp_async_ca_16_or_zero(
                &s_a[0][r][(cu ^ (r & 7u)) << 4],
                x_fp8 + (unsigned long long)s_tok[r] * k_dim + (cu << 4),
                src_sz
            );
        }
        {
            const unsigned char* gw_base = (const unsigned char*)gate_w_ptrs[e];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned int wn = (unsigned int)(s * 32) + r_grp;
                moe_cp_async_cg_16(
                    &s_gw[wn][(cu ^ (wn & 7u)) << 4],
                    gw_base + (unsigned long long)(n_blk_base + wn) * k_dim + (cu << 4)
                );
            }
            moe_cp_async_commit();
        }
        {
            const unsigned char* uw_base = (const unsigned char*)up_w_ptrs[e];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned int wn = (unsigned int)(s * 32) + r_grp;
                moe_cp_async_cg_16(
                    &s_uw[wn][(cu ^ (wn & 7u)) << 4],
                    uw_base + (unsigned long long)(n_blk_base + wn) * k_dim + (cu << 4)
                );
            }
            moe_cp_async_commit();
        }

        for (unsigned int kb = 0; kb < num_kb; ++kb) {
            unsigned int cur = kb & 1u;
            unsigned int nxt = (kb + 1u) & 1u;
            moe_cp_async_wait_1();
            __syncthreads();

            if (warp_active) {
                unsigned long long sc_idx = (unsigned long long)n_blk * num_kb + kb;
                unsigned int row0_base = warp_m * 32u + (unsigned int)g;
                float gs_inv = ((const float*)gate_ws_ptrs[e])[sc_idx];
                float s0a = s_ascale[cur][row0_base] * gs_inv;
                float s0b = s_ascale[cur][row0_base + 8u] * gs_inv;
                float s1a = s_ascale[cur][row0_base + 16u] * gs_inv;
                float s1b = s_ascale[cur][row0_base + 24u] * gs_inv;
                unsigned int a_r0 = warp_m * 32u + (lane & 15u);
                unsigned int a_r1 = warp_m * 32u + 16u + (lane & 15u);
                unsigned int w_r_base = warp_n * 32u + (lane & 7u);
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    unsigned int wn_loc = w_r_base + (unsigned int)(nc * 8);
                    float gd[2][4] = {};
                    #pragma unroll 2
                    for (int ks = 0; ks < 4; ++ks) {
                        unsigned int b_col = (((unsigned int)(ks * 2) + ((lane >> 3) & 1u)) ^ (lane & 7u)) << 4;
                        unsigned int a_col = (((unsigned int)(ks * 2) + (lane >> 4)) ^ (lane & 7u)) << 4;
                        unsigned int gb0, gb1;
                        moe_ldmatrix_x2_b16(gb0, gb1, &s_gw[wn_loc][b_col]);
                        unsigned int a0_0, a1_0, a2_0, a3_0;
                        moe_ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &s_a[cur][a_r0][a_col]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                            : "=f"(gd[0][0]), "=f"(gd[0][1]), "=f"(gd[0][2]), "=f"(gd[0][3])
                            : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(gb0), "r"(gb1),
                              "f"(gd[0][0]), "f"(gd[0][1]), "f"(gd[0][2]), "f"(gd[0][3])
                        );
                        unsigned int a0_1, a1_1, a2_1, a3_1;
                        moe_ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &s_a[cur][a_r1][a_col]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                            : "=f"(gd[1][0]), "=f"(gd[1][1]), "=f"(gd[1][2]), "=f"(gd[1][3])
                            : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(gb0), "r"(gb1),
                              "f"(gd[1][0]), "f"(gd[1][1]), "f"(gd[1][2]), "f"(gd[1][3])
                        );
                    }
                    g_acc[0][nc][0] += gd[0][0] * s0a;
                    g_acc[0][nc][1] += gd[0][1] * s0a;
                    g_acc[0][nc][2] += gd[0][2] * s0b;
                    g_acc[0][nc][3] += gd[0][3] * s0b;
                    g_acc[1][nc][0] += gd[1][0] * s1a;
                    g_acc[1][nc][1] += gd[1][1] * s1a;
                    g_acc[1][nc][2] += gd[1][2] * s1b;
                    g_acc[1][nc][3] += gd[1][3] * s1b;
                }
            }

            moe_cp_async_wait_0();
            __syncthreads();

            if (kb + 1u < num_kb) {
                if (tid < 64u) {
                    s_ascale[nxt][tid] = (tid < (unsigned int)row_count)
                        ? act_scales[(unsigned long long)s_tok[tid] * num_kb + (kb + 1u)]
                        : 0.f;
                }
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    unsigned int r = (unsigned int)(s * 32) + r_grp;
                    int src_sz = (r < (unsigned int)row_count) ? 16 : 0;
                    moe_cp_async_ca_16_or_zero(
                        &s_a[nxt][r][(cu ^ (r & 7u)) << 4],
                        x_fp8 + (unsigned long long)s_tok[r] * k_dim + ((kb + 1u) << 7) + (cu << 4),
                        src_sz
                    );
                }
                const unsigned char* gw_base = (const unsigned char*)gate_w_ptrs[e];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    unsigned int wn = (unsigned int)(s * 32) + r_grp;
                    moe_cp_async_cg_16(
                        &s_gw[wn][(cu ^ (wn & 7u)) << 4],
                        gw_base + (unsigned long long)(n_blk_base + wn) * k_dim + ((kb + 1u) << 7) + (cu << 4)
                    );
                }
                moe_cp_async_commit();
            }

            if (warp_active) {
                unsigned long long sc_idx = (unsigned long long)n_blk * num_kb + kb;
                unsigned int row0_base = warp_m * 32u + (unsigned int)g;
                float us_inv = ((const float*)up_ws_ptrs[e])[sc_idx];
                float s0a = s_ascale[cur][row0_base] * us_inv;
                float s0b = s_ascale[cur][row0_base + 8u] * us_inv;
                float s1a = s_ascale[cur][row0_base + 16u] * us_inv;
                float s1b = s_ascale[cur][row0_base + 24u] * us_inv;
                unsigned int a_r0 = warp_m * 32u + (lane & 15u);
                unsigned int a_r1 = warp_m * 32u + 16u + (lane & 15u);
                unsigned int w_r_base = warp_n * 32u + (lane & 7u);
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    unsigned int wn_loc = w_r_base + (unsigned int)(nc * 8);
                    float ud[2][4] = {};
                    #pragma unroll 2
                    for (int ks = 0; ks < 4; ++ks) {
                        unsigned int b_col = (((unsigned int)(ks * 2) + ((lane >> 3) & 1u)) ^ (lane & 7u)) << 4;
                        unsigned int a_col = (((unsigned int)(ks * 2) + (lane >> 4)) ^ (lane & 7u)) << 4;
                        unsigned int ub0, ub1;
                        moe_ldmatrix_x2_b16(ub0, ub1, &s_uw[wn_loc][b_col]);
                        unsigned int a0_0, a1_0, a2_0, a3_0;
                        moe_ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &s_a[cur][a_r0][a_col]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                            : "=f"(ud[0][0]), "=f"(ud[0][1]), "=f"(ud[0][2]), "=f"(ud[0][3])
                            : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(ub0), "r"(ub1),
                              "f"(ud[0][0]), "f"(ud[0][1]), "f"(ud[0][2]), "f"(ud[0][3])
                        );
                        unsigned int a0_1, a1_1, a2_1, a3_1;
                        moe_ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &s_a[cur][a_r1][a_col]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                            : "=f"(ud[1][0]), "=f"(ud[1][1]), "=f"(ud[1][2]), "=f"(ud[1][3])
                            : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(ub0), "r"(ub1),
                              "f"(ud[1][0]), "f"(ud[1][1]), "f"(ud[1][2]), "f"(ud[1][3])
                        );
                    }
                    u_acc[0][nc][0] += ud[0][0] * s0a;
                    u_acc[0][nc][1] += ud[0][1] * s0a;
                    u_acc[0][nc][2] += ud[0][2] * s0b;
                    u_acc[0][nc][3] += ud[0][3] * s0b;
                    u_acc[1][nc][0] += ud[1][0] * s1a;
                    u_acc[1][nc][1] += ud[1][1] * s1a;
                    u_acc[1][nc][2] += ud[1][2] * s1b;
                    u_acc[1][nc][3] += ud[1][3] * s1b;
                }
            }
            __syncthreads();

            if (kb + 1u < num_kb) {
                const unsigned char* uw_base = (const unsigned char*)up_w_ptrs[e];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    unsigned int wn = (unsigned int)(s * 32) + r_grp;
                    moe_cp_async_cg_16(
                        &s_uw[wn][(cu ^ (wn & 7u)) << 4],
                        uw_base + (unsigned long long)(n_blk_base + wn) * k_dim + ((kb + 1u) << 7) + (cu << 4)
                    );
                }
                moe_cp_async_commit();
            }
        }

        if (warp_active) {
            #pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                int r0 = (int)(warp_m * 32u) + mr * 16 + g;
                int r1 = r0 + 8;
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    unsigned int c_local = warp_n * 32u + (unsigned int)(nc * 8 + t * 2);
                    if (r0 < row_count) {
                        unsigned int p0 = (unsigned int)bf16_swiglu(g_acc[mr][nc][0], u_acc[mr][nc][0])
                            | ((unsigned int)bf16_swiglu(g_acc[mr][nc][1], u_acc[mr][nc][1]) << 16);
                        *(unsigned int*)(&s_mid[r0][c_local]) = p0;
                    }
                    if (r1 < row_count) {
                        unsigned int p1 = (unsigned int)bf16_swiglu(g_acc[mr][nc][2], u_acc[mr][nc][2])
                            | ((unsigned int)bf16_swiglu(g_acc[mr][nc][3], u_acc[mr][nc][3]) << 16);
                        *(unsigned int*)(&s_mid[r1][c_local]) = p1;
                    }
                }
            }
        }
        __syncthreads();

        // 2-pass 256-thread fused block-128 dynamic FP8 quantization of `s_mid[0..row_count-1][0..127]`.
        #pragma unroll
        for (unsigned int pass = 0; pass < 2u; ++pass) {
            unsigned int q_r = pass * 32u + (tid >> 3);
            bool row_valid = (q_r < (unsigned int)row_count);
            uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
            float amax = 0.f;
            if (row_valid) {
                u0 = *(const uint4*)(&s_mid[q_r][col_off]);
                u1 = *(const uint4*)(&s_mid[q_r][col_off + 8u]);
                amax = fmaxf(amax_bf16_u4(u0), amax_bf16_u4(u1));
            }
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
            }
            if (row_valid) {
                float block_scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
                if (q_sub == 0u) {
                    mid_scales[(unsigned long long)(row_start + (int)q_r) * num_nb + n_blk] = block_scale;
                }
                uint4 out_q;
                out_q.x = quantize_pack4_u2(u0.x, u0.y, block_scale);
                out_q.y = quantize_pack4_u2(u0.z, u0.w, block_scale);
                out_q.z = quantize_pack4_u2(u1.x, u1.y, block_scale);
                out_q.w = quantize_pack4_u2(u1.z, u1.w, block_scale);
                *(uint4*)(mid_fp8 + (unsigned long long)(row_start + (int)q_r) * n_dim + (unsigned long long)n_blk * 128ull + col_off) = out_q;
            }
        }
        __syncthreads();
    }
#endif
}

// 64x128 Grouped Tensor Core m16n8k32 down_proj with double-buffered s_a[2] (16 KiB dynamic smem) + s_dw[2].
// Persistent work-stealing over `(tile_idx, n_blk)` in tile-fastest order (`Grid = (persistent_ctas, 1, 1)`).
extern "C" __global__ __launch_bounds__(256, 2) void fp8_grouped_down_mma_bf16(
    const unsigned char* __restrict__ mid_fp8,
    const float* __restrict__ mid_scales,
    const unsigned long long* __restrict__ down_w_ptrs,
    const unsigned long long* __restrict__ down_ws_ptrs,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_desc,
    int* __restrict__ tile_meta,
    unsigned short* __restrict__ down_out,
    unsigned int n_dim,
    unsigned int k_dim
) {
#if __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) unsigned char smem_dyn[];
    unsigned char (*s_a)[64][128] = (unsigned char (*)[64][128])smem_dyn;
    __shared__ __align__(16) int s_slots[64];
    __shared__ __align__(16) float s_ascale[2][64];
    __shared__ __align__(16) unsigned char s_dw[2][128][128];
    __shared__ int s_job;

    int total_tiles = tile_meta[2];
    int total_jobs = total_tiles * (int)(n_dim >> 7);
    unsigned int tid = threadIdx.x;
    unsigned int num_kb = k_dim >> 7;
    unsigned int warp_id = tid >> 5, lane = tid & 31u;
    unsigned int warp_m = warp_id >> 2, warp_n = warp_id & 3u;
    int g = (int)(lane >> 2), t = (int)(lane & 3u);
    unsigned int r_grp = tid >> 3, cu = tid & 7u;

    for (;;) {
        if (tid == 0u) {
            s_job = atomicAdd(&tile_meta[1], 1);
        }
        __syncthreads();
        int job = s_job;
        if (job >= total_jobs) break;
        int tile_idx = job % total_tiles;
        unsigned int n_blk = (unsigned int)(job / total_tiles);
        int e = tile_desc[tile_idx * 4 + 0];
        int row_start = tile_desc[tile_idx * 4 + 1];
        int row_count = tile_desc[tile_idx * 4 + 2];

        if (tid < 64u) {
            s_slots[tid] = (tid < (unsigned int)row_count) ? sorted_slots[row_start + (int)tid] : 0;
            s_ascale[0][tid] = (tid < (unsigned int)row_count)
                ? mid_scales[(unsigned long long)(row_start + (int)tid) * num_kb]
                : 0.f;
        }

        const unsigned char* dw_base = (const unsigned char*)down_w_ptrs[e];
        const float* dws_base = (const float*)down_ws_ptrs[e];

        unsigned int n_blk_base = n_blk * 128u;
        unsigned int n_base = n_blk_base + warp_n * 32u;
        bool warp_active = ((int)(warp_m * 32u) < row_count);
        float d_acc[2][4][4] = {};

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            unsigned int wn = (unsigned int)(s * 32) + r_grp;
            moe_cp_async_cg_16(
                &s_dw[0][wn][(cu ^ (wn & 7u)) << 4],
                dw_base + (unsigned long long)(n_blk_base + wn) * k_dim + (cu << 4)
            );
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned int r = (unsigned int)(s * 32) + r_grp;
            int r_src = (r < (unsigned int)row_count) ? (row_start + (int)r) : 0;
            int src_sz = (r < (unsigned int)row_count) ? 16 : 0;
            moe_cp_async_ca_16_or_zero(
                &s_a[0][r][(cu ^ (r & 7u)) << 4],
                mid_fp8 + (unsigned long long)r_src * k_dim + (cu << 4),
                src_sz
            );
        }
        moe_cp_async_commit();
        __syncthreads();

        for (unsigned int kb = 0; kb < num_kb; ++kb) {
            unsigned int cur = kb & 1u;
            unsigned int nxt = (kb + 1u) & 1u;
            if (kb + 1u < num_kb) {
                if (tid < 64u) {
                    s_ascale[nxt][tid] = (tid < (unsigned int)row_count)
                        ? mid_scales[(unsigned long long)(row_start + (int)tid) * num_kb + (kb + 1u)]
                        : 0.f;
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    unsigned int wn = (unsigned int)(s * 32) + r_grp;
                    moe_cp_async_cg_16(
                        &s_dw[nxt][wn][(cu ^ (wn & 7u)) << 4],
                        dw_base + (unsigned long long)(n_blk_base + wn) * k_dim + ((kb + 1u) << 7) + (cu << 4)
                    );
                }
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    unsigned int r = (unsigned int)(s * 32) + r_grp;
                    int r_src = (r < (unsigned int)row_count) ? (row_start + (int)r) : 0;
                    int src_sz = (r < (unsigned int)row_count) ? 16 : 0;
                    moe_cp_async_ca_16_or_zero(
                        &s_a[nxt][r][(cu ^ (r & 7u)) << 4],
                        mid_fp8 + (unsigned long long)r_src * k_dim + ((kb + 1u) << 7) + (cu << 4),
                        src_sz
                    );
                }
                moe_cp_async_commit();
                moe_cp_async_wait_1();
            } else {
                moe_cp_async_wait_0();
            }
            __syncthreads();

            if (warp_active) {
                unsigned long long sc_idx = (unsigned long long)n_blk * num_kb + kb;
                float ds_inv = dws_base[sc_idx];
                unsigned int row0_base = warp_m * 32u + (unsigned int)g;
                float s0a = s_ascale[cur][row0_base] * ds_inv, s0b = s_ascale[cur][row0_base + 8u] * ds_inv;
                float s1a = s_ascale[cur][row0_base + 16u] * ds_inv, s1b = s_ascale[cur][row0_base + 24u] * ds_inv;
                unsigned int a_r0 = warp_m * 32u + (lane & 15u);
                unsigned int a_r1 = warp_m * 32u + 16u + (lane & 15u);
                unsigned int w_r_base = warp_n * 32u + (lane & 7u);

                #pragma unroll
                for (int ncp = 0; ncp < 2; ++ncp) {
                    float dd[2][2][4] = {};
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        unsigned int a0_0, a1_0, a2_0, a3_0;
                        unsigned int a0_1, a1_1, a2_1, a3_1;
                        unsigned int a_col = (((unsigned int)(ks * 2) + (lane >> 4)) ^ (lane & 7u)) << 4;
                        moe_ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &s_a[cur][a_r0][a_col]);
                        moe_ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &s_a[cur][a_r1][a_col]);
                        unsigned int b_col = (((unsigned int)(ks * 2) + ((lane >> 3) & 1u)) ^ (lane & 7u)) << 4;
                        #pragma unroll
                        for (int nci = 0; nci < 2; ++nci) {
                            unsigned int wn_loc = w_r_base + (unsigned int)((ncp * 2 + nci) * 8);
                            unsigned int db0, db1;
                            moe_ldmatrix_x2_b16(db0, db1, &s_dw[cur][wn_loc][b_col]);
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                                : "=f"(dd[nci][0][0]), "=f"(dd[nci][0][1]), "=f"(dd[nci][0][2]), "=f"(dd[nci][0][3])
                                : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(db0), "r"(db1),
                                  "f"(dd[nci][0][0]), "f"(dd[nci][0][1]), "f"(dd[nci][0][2]), "f"(dd[nci][0][3])
                            );
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                                : "=f"(dd[nci][1][0]), "=f"(dd[nci][1][1]), "=f"(dd[nci][1][2]), "=f"(dd[nci][1][3])
                                : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(db0), "r"(db1),
                                  "f"(dd[nci][1][0]), "f"(dd[nci][1][1]), "f"(dd[nci][1][2]), "f"(dd[nci][1][3])
                            );
                        }
                    }
                    #pragma unroll
                    for (int nci = 0; nci < 2; ++nci) {
                        int nc = ncp * 2 + nci;
                        d_acc[0][nc][0] += dd[nci][0][0] * s0a;
                        d_acc[0][nc][1] += dd[nci][0][1] * s0a;
                        d_acc[0][nc][2] += dd[nci][0][2] * s0b;
                        d_acc[0][nc][3] += dd[nci][0][3] * s0b;
                        d_acc[1][nc][0] += dd[nci][1][0] * s1a;
                        d_acc[1][nc][1] += dd[nci][1][1] * s1a;
                        d_acc[1][nc][2] += dd[nci][1][2] * s1b;
                        d_acc[1][nc][3] += dd[nci][1][3] * s1b;
                    }
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            #pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                int r0 = (int)(warp_m * 32u) + mr * 16 + g;
                int r1 = r0 + 8;
                if (r0 < row_count) {
                    unsigned long long dst0 = (unsigned long long)s_slots[r0] * n_dim;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        unsigned int c0 = n_base + (unsigned int)(c * 8 + t * 2);
                        unsigned int p0 = (unsigned int)f32_to_bf16_rne(d_acc[mr][c][0])
                            | ((unsigned int)f32_to_bf16_rne(d_acc[mr][c][1]) << 16);
                        *(unsigned int*)(&down_out[dst0 + c0]) = p0;
                    }
                }
                if (r1 < row_count) {
                    unsigned long long dst1 = (unsigned long long)s_slots[r1] * n_dim;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        unsigned int c0 = n_base + (unsigned int)(c * 8 + t * 2);
                        unsigned int p1 = (unsigned int)f32_to_bf16_rne(d_acc[mr][c][2])
                            | ((unsigned int)f32_to_bf16_rne(d_acc[mr][c][3]) << 16);
                        *(unsigned int*)(&down_out[dst1 + c0]) = p1;
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

// Control kernel WITHOUT activation quantization (`noact`), used to prove tolerance gate catches it.
// Grid = (M, cdiv(N, 8), 1), Block = (256, 1, 1).
extern "C" __global__ void fp8_block128_noact_gemm_bf16(
    const unsigned short* __restrict__ x_bf16,
    const unsigned char* __restrict__ w_fp8,
    const float* __restrict__ w_scale_inv,
    unsigned short* __restrict__ y_bf16,
    unsigned int n_dim,
    unsigned int k_dim
) {
    __shared__ float lut[256];
    lut[threadIdx.x] = decode_e4m3_raw(threadIdx.x);
    __syncthreads();

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int m = blockIdx.x;
    unsigned int n = blockIdx.y * 8u + warp_id;
    if (n >= n_dim) {
        return;
    }

    unsigned int num_kb = k_dim >> 7;
    const unsigned short* x_row = x_bf16 + (unsigned long long)m * k_dim;
    const unsigned char* w_row = w_fp8 + (unsigned long long)n * k_dim;
    const float* w_scales = w_scale_inv + (unsigned long long)(n >> 7) * num_kb;

    float acc = 0.0f;
    for (unsigned int kb = 0; kb < num_kb; ++kb) {
        unsigned int base = (kb << 7) + (lane << 2);
        unsigned int w4 = *(const unsigned int*)(w_row + base);

        float dot = 0.0f;
        dot += bf16_to_f32(x_row[base])      * lut[w4 & 0xFFu];
        dot += bf16_to_f32(x_row[base + 1u]) * lut[(w4 >> 8) & 0xFFu];
        dot += bf16_to_f32(x_row[base + 2u]) * lut[(w4 >> 16) & 0xFFu];
        dot += bf16_to_f32(x_row[base + 3u]) * lut[(w4 >> 24) & 0xFFu];

        float sum = warp_sum(dot);
        if (lane == 0u) {
            acc += sum * w_scales[kb];
        }
    }
    if (lane == 0u) {
        y_bf16[(unsigned long long)m * n_dim + n] = f32_to_bf16_rne(acc);
    }
}

// SwiGLU with PyTorch BF16 rounding between silu(gate) and * up (uint4 vectorized on aligned multiples of 8).
extern "C" __global__ void swiglu_bf16(
    const unsigned short* __restrict__ gate_bf16,
    const unsigned short* __restrict__ up_bf16,
    unsigned short* __restrict__ out_bf16,
    unsigned int rows,
    unsigned int inner_dim,
    unsigned int gate_stride,
    unsigned int up_stride
) {
    unsigned int s = blockIdx.y;
    if (s >= rows) return;
    if ((inner_dim & 7u) == 0u && gate_stride == inner_dim && up_stride == inner_dim
        && (((unsigned long long)gate_bf16 | (unsigned long long)up_bf16 | (unsigned long long)out_bf16) & 15ull) == 0ull) {
        unsigned int vec_dim = inner_dim >> 3;
        unsigned int jv = blockIdx.x * blockDim.x + threadIdx.x;
        if (jv >= vec_dim) return;
        unsigned long long off = (unsigned long long)s * vec_dim + jv;
        uint4 gv = ((const uint4*)gate_bf16)[off];
        uint4 uv = ((const uint4*)up_bf16)[off];
        unsigned short* gp = (unsigned short*)&gv;
        unsigned short* up = (unsigned short*)&uv;
        uint4 ov;
        unsigned short* op = (unsigned short*)&ov;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float g = bf16_to_f32(gp[e]);
            float u = bf16_to_f32(up[e]);
            float silu_g = bf16_to_f32(f32_to_bf16_rne(g / (1.0f + expf(-g))));
            op[e] = f32_to_bf16_rne(silu_g * u);
        }
        ((uint4*)out_bf16)[off] = ov;
        return;
    }
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= inner_dim) {
        return;
    }
    float g = bf16_to_f32(gate_bf16[(unsigned long long)s * gate_stride + j]);
    float u = bf16_to_f32(up_bf16[(unsigned long long)s * up_stride + j]);
    float silu_g = bf16_to_f32(f32_to_bf16_rne(g / (1.0f + expf(-g))));
    out_bf16[(unsigned long long)s * inner_dim + j] = f32_to_bf16_rne(silu_g * u);
}

// Deterministic routed-expert weighted reduction matching `finegrained_fp8.py` lines 603-614.
extern "C" __global__ void expert_weighted_sum_bf16(
    const unsigned short* __restrict__ down_bf16,
    const unsigned short* __restrict__ top_k_weights_bf16,
    unsigned short* __restrict__ out_bf16,
    unsigned int num_tokens,
    unsigned int top_k,
    unsigned int hidden_dim
) {
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (t >= num_tokens || h >= hidden_dim) {
        return;
    }
    float sum = 0.0f;
    for (unsigned int k = 0; k < top_k; ++k) {
        unsigned long long slot = (unsigned long long)t * top_k + k;
        float d = bf16_to_f32(down_bf16[slot * hidden_dim + h]);
        float w = bf16_to_f32(top_k_weights_bf16[slot]);
        sum += bf16_to_f32(f32_to_bf16_rne(d * w));
    }
    out_bf16[(unsigned long long)t * hidden_dim + h] = f32_to_bf16_rne(sum);
}

// Shared expert sigmoid gating: out[t, h] = bf16(bf16(sigmoid(gate[t])) * shared_out[t, h]).
extern "C" __global__ void sigmoid_gate_mul_bf16(
    const unsigned short* __restrict__ shared_out,
    const unsigned short* __restrict__ gate_logits,
    unsigned short* __restrict__ out_bf16,
    unsigned int num_tokens,
    unsigned int hidden_dim
) {
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (t >= num_tokens || h >= hidden_dim) {
        return;
    }
    float g = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(gate_logits[t])))));
    float v = bf16_to_f32(shared_out[(unsigned long long)t * hidden_dim + h]);
    out_bf16[(unsigned long long)t * hidden_dim + h] = f32_to_bf16_rne(g * v);
}
extern "C" __global__ void embed_rows(const unsigned short* table, const unsigned int* ids,
    unsigned short* out, unsigned int width) {
    unsigned long long row = blockIdx.x;
    for (unsigned int i = threadIdx.x; i < width; i += blockDim.x)
        out[row * width + i] = table[(unsigned long long)ids[row] * width + i];
}

// Fast decode path duplicating one embedding row across all 4 residual streams without HtoD upload.
extern "C" __global__ void embed_one_repeat4(const unsigned short* __restrict__ table,
    unsigned int id, unsigned short* __restrict__ out, unsigned int width) {
    unsigned long long src_row = (unsigned long long)id * width;
    unsigned long long dst_row = (unsigned long long)blockIdx.x * width;
    for (unsigned int i = threadIdx.x; i < width; i += blockDim.x) {
        out[dst_row + i] = table[src_row + i];
    }
}

// Grid = (4, rows, 1): the embedding of each row, once per residual stream.
extern "C" __global__ void embed_step_rows(const unsigned short* __restrict__ table,
    const StepRows* __restrict__ d, unsigned short* __restrict__ out, unsigned int width) {
    unsigned long long src_row = (unsigned long long)d->id[blockIdx.y] * width;
    unsigned long long dst_row = (unsigned long long)(blockIdx.y * 4u + blockIdx.x) * width;
    for (unsigned int i = threadIdx.x; i < width; i += blockDim.x) {
        out[dst_row + i] = table[src_row + i];
    }
}

// One block per group. Keep the reference FP32 mean's four independent
// accumulators and reduction order, including for short decode batches.
extern "C" __global__ void qwen_rms(const unsigned short* x, const unsigned short* w,
    const unsigned short* gate, unsigned short* y, unsigned int width,
    unsigned int group, float eps, int gated) {
    __shared__ float sums[512];
    unsigned int tid = threadIdx.x;
    unsigned long long base = (unsigned long long)blockIdx.x * group;
    float a[4] = {};
    for (unsigned int j = tid * 4; j < group; j += blockDim.x * 4) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float f = bf16_to_f32(x[base+j+v]);
            a[v] += f*f;
        }
    }
    sums[tid] = a[0]+a[1]+a[2]+a[3];
    __syncthreads();
    for (unsigned int stride=blockDim.x/2; stride; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid+stride];
        __syncthreads();
    }
    float scale = rsqrtf(__fadd_rn(sums[0] / group, eps));
    for (unsigned int i=tid; i<group; i+=blockDim.x) {
        float norm = bf16_to_f32(x[base+i]) * scale;
        float weight = bf16_to_f32(w[base%width+i]);
        if (gated) {
            float z = bf16_to_f32(gate[base+i]);
            float weighted = bf16_to_f32(f32_to_bf16_rne(weight * bf16_to_f32(f32_to_bf16_rne(norm))));
            y[base+i] = f32_to_bf16_rne(weighted * (1.0f / (1.0f + expf(-z))));
        } else {
            y[base+i] = f32_to_bf16_rne(norm * (1.0f + weight));
        }
    }
}

__device__ __forceinline__ uint2 qwen_rms_norm_pack4(
    uint2 xv,
    uint2 wv,
    uint2 gv,
    float scale,
    int gated
) {
    unsigned short xs[4] = {
        (unsigned short)(xv.x & 0xFFFFu),
        (unsigned short)(xv.x >> 16),
        (unsigned short)(xv.y & 0xFFFFu),
        (unsigned short)(xv.y >> 16),
    };
    unsigned short ws[4] = {
        (unsigned short)(wv.x & 0xFFFFu),
        (unsigned short)(wv.x >> 16),
        (unsigned short)(wv.y & 0xFFFFu),
        (unsigned short)(wv.y >> 16),
    };
    unsigned short gs[4] = {
        (unsigned short)(gv.x & 0xFFFFu),
        (unsigned short)(gv.x >> 16),
        (unsigned short)(gv.y & 0xFFFFu),
        (unsigned short)(gv.y >> 16),
    };
    unsigned short ys[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        float norm = bf16_to_f32(xs[v]) * scale;
        float weight = bf16_to_f32(ws[v]);
        if (gated) {
            float z = bf16_to_f32(gs[v]);
            float weighted = bf16_to_f32(f32_to_bf16_rne(weight * bf16_to_f32(f32_to_bf16_rne(norm))));
            ys[v] = f32_to_bf16_rne(weighted * (1.0f / (1.0f + expf(-z))));
        } else {
            ys[v] = f32_to_bf16_rne(norm * (1.0f + weight));
        }
    }
    return make_uint2(
        (unsigned int)ys[0] | ((unsigned int)ys[1] << 16),
        (unsigned int)ys[2] | ((unsigned int)ys[3] << 16)
    );
}

// 8-warp barrier-free RMSNorm matching `qwen_rms` (`threads == 32`) bit-for-bit with uint2 I/O.
// Grid = (cdiv(total_groups, 8), 1, 1), Block = (256, 1, 1).
extern "C" __global__ void qwen_rms_warp32(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    const unsigned short* __restrict__ gate,
    unsigned short* __restrict__ y,
    unsigned int total_groups,
    unsigned int width,
    unsigned int group,
    float eps,
    int gated
) {
    unsigned int grp = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (grp >= total_groups) return;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long base = (unsigned long long)grp * group;
    unsigned long long wbase = base % width;

    if (group == 128u) {
        unsigned int j = lane * 4u;
        uint2 xv = *(const uint2*)(x + base + j);
        float f0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu));
        float f1 = bf16_to_f32((unsigned short)(xv.x >> 16));
        float f2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu));
        float f3 = bf16_to_f32((unsigned short)(xv.y >> 16));
        float s = ((__fmul_rn(f0, f0) + __fmul_rn(f1, f1)) + __fmul_rn(f2, f2)) + __fmul_rn(f3, f3);
        for (int stride = 16; stride > 0; stride >>= 1) {
            s += __shfl_down_sync(0xFFFFFFFFu, s, stride);
        }
        float s0 = __shfl_sync(0xFFFFFFFFu, s, 0);
        float scale = rsqrtf(__fadd_rn(s0 / 128.0f, eps));
        uint2 wv = *(const uint2*)(w + wbase + j);
        uint2 gv = gated ? *(const uint2*)(gate + base + j) : make_uint2(0u, 0u);
        *(uint2*)(y + base + j) = qwen_rms_norm_pack4(xv, wv, gv, scale, gated);
        return;
    }

    if (group == 2048u && !gated) {
        uint2 x_reg[16];
        float a[4] = {};
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            unsigned int j = (unsigned int)it * 128u + lane * 4u;
            uint2 xv = *(const uint2*)(x + base + j);
            x_reg[it] = xv;
            unsigned short xs[4] = {
                (unsigned short)(xv.x & 0xFFFFu),
                (unsigned short)(xv.x >> 16),
                (unsigned short)(xv.y & 0xFFFFu),
                (unsigned short)(xv.y >> 16),
            };
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float f = bf16_to_f32(xs[v]);
                a[v] += f * f;
            }
        }
        float s = a[0] + a[1] + a[2] + a[3];
        for (int stride = 16; stride > 0; stride >>= 1) {
            s += __shfl_down_sync(0xFFFFFFFFu, s, stride);
        }
        float s0 = __shfl_sync(0xFFFFFFFFu, s, 0);
        float scale = rsqrtf(__fadd_rn(s0 / 2048.0f, eps));
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            unsigned int j = (unsigned int)it * 128u + lane * 4u;
            uint2 wv = *(const uint2*)(w + wbase + j);
            *(uint2*)(y + base + j) = qwen_rms_norm_pack4(x_reg[it], wv, make_uint2(0u, 0u), scale, 0);
        }
        return;
    }

    float a[4] = {};
    for (unsigned int j = lane * 4u; j < group; j += 128u) {
        uint2 xv = *(const uint2*)(x + base + j);
        unsigned short xs[4] = {
            (unsigned short)(xv.x & 0xFFFFu),
            (unsigned short)(xv.x >> 16),
            (unsigned short)(xv.y & 0xFFFFu),
            (unsigned short)(xv.y >> 16),
        };
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float f = bf16_to_f32(xs[v]);
            a[v] += f * f;
        }
    }
    float s = a[0] + a[1] + a[2] + a[3];
    for (int stride = 16; stride > 0; stride >>= 1) {
        s += __shfl_down_sync(0xFFFFFFFFu, s, stride);
    }
    float s0 = __shfl_sync(0xFFFFFFFFu, s, 0);
    float scale = rsqrtf(__fadd_rn(s0 / group, eps));
    for (unsigned int j = lane * 4u; j < group; j += 128u) {
        uint2 xv = *(const uint2*)(x + base + j);
        uint2 wv = *(const uint2*)(w + wbase + j);
        uint2 gv = gated ? *(const uint2*)(gate + base + j) : make_uint2(0u, 0u);
        *(uint2*)(y + base + j) = qwen_rms_norm_pack4(xv, wv, gv, scale, gated);
    }
}

extern "C" __global__ void mix_silu(unsigned short* x, unsigned int count, unsigned int streams) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(x[i]) / streams));
    x[i] = f32_to_bf16_rne(v / (1.0f + expf(-v)));
}

extern "C" __global__ void mix_mean(const unsigned short* x, const unsigned short* logits,
    unsigned short* y, unsigned int hidden, unsigned int streams, unsigned int count) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned long long base = (unsigned long long)(i / hidden) * hidden * streams + i % hidden;
    float sum = 0;
    for (unsigned int s=0; s<streams; ++s) {
        unsigned long long j = base + s * hidden;
        float w = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(logits[j])))));
        sum += bf16_to_f32(f32_to_bf16_rne(w * bf16_to_f32(x[j])));
    }
    y[i] = f32_to_bf16_rne(sum / streams);
}
// Qwen4: 8-warp barrier-free top-8 of 256 router (1 warp/token, lowest ID wins ties).
// Grid = (cdiv(num_tokens, 8), 1, 1), Block = (256, 1, 1).
extern "C" __global__ void route_256_8(
    const unsigned short* __restrict__ logits,
    int* __restrict__ ids,
    unsigned short* __restrict__ scores,
    unsigned int num_tokens
) {
    __shared__ float s_sel[8][8];
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int tok = blockIdx.x * 8u + warp;
    if (tok >= num_tokens) return;

    float v[8];
    unsigned long long row_off = (unsigned long long)tok * 256ull;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v[r] = bf16_to_f32(logits[row_off + (unsigned long long)(r * 32) + lane]);
    }
    for (int k = 0; k < 8; ++k) {
        float best_v = v[0];
        int best_e = (int)lane;
        #pragma unroll
        for (int r = 1; r < 8; ++r) {
            int cand_e = r * 32 + (int)lane;
            if (v[r] > best_v) {
                best_v = v[r];
                best_e = cand_e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0u) {
            ids[(unsigned long long)tok * 8ull + k] = best_e;
            s_sel[warp][k] = best_v;
        }
        if ((best_e & 31) == (int)lane) {
            int win_r = best_e >> 5;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r == win_r) v[r] = -__int_as_float(0x7f800000);
            }
        }
    }
    if (lane == 0u) {
        float sum = 0.0f, maximum = s_sel[warp][0];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float ex = expf(s_sel[warp][k] - maximum);
            s_sel[warp][k] = ex;
            sum += ex;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            scores[(unsigned long long)tok * 8ull + k] = f32_to_bf16_rne(s_sel[warp][k] / sum);
        }
    }
}

extern "C" __global__ void injection_weights(unsigned short* x, unsigned int count, unsigned int streams) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    float v=bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(x[i])/streams));
    x[i]=f32_to_bf16_rne(2.0f/(1.0f+expf(-v)));
}

// Fuses mix_mean over [n, hidden] and injection_weights in-place over [n, streams] (uint4 vectorized on aligned multiples of 8).
extern "C" __global__ void mix_mean_and_inject(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ logits,
    unsigned short* __restrict__ y,
    unsigned short* __restrict__ inj,
    unsigned int hidden,
    unsigned int streams,
    unsigned int mix_count,
    unsigned int inj_count
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((hidden & 7u) == 0u && (((unsigned long long)x | (unsigned long long)logits | (unsigned long long)y) & 15ull) == 0ull) {
        unsigned int vec_mix = mix_count >> 3;
        if (i < vec_mix) {
            unsigned int vec_h = hidden >> 3;
            unsigned int tok = i / vec_h;
            unsigned int colv = i % vec_h;
            unsigned long long base_v = (unsigned long long)tok * vec_h * streams + colv;
            float sum[8] = {};
            if (streams == 4u) {
                #pragma unroll
                for (unsigned int s = 0u; s < 4u; ++s) {
                    uint4 xv = ((const uint4*)x)[base_v + (unsigned long long)s * vec_h];
                    uint4 lv = ((const uint4*)logits)[base_v + (unsigned long long)s * vec_h];
                    const unsigned short* xp = (const unsigned short*)&xv;
                    const unsigned short* lp = (const unsigned short*)&lv;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float w = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(lp[e])))));
                        sum[e] += bf16_to_f32(f32_to_bf16_rne(w * bf16_to_f32(xp[e])));
                    }
                }
            } else {
                for (unsigned int s = 0; s < streams; ++s) {
                    uint4 xv = ((const uint4*)x)[base_v + (unsigned long long)s * vec_h];
                    uint4 lv = ((const uint4*)logits)[base_v + (unsigned long long)s * vec_h];
                    const unsigned short* xp = (const unsigned short*)&xv;
                    const unsigned short* lp = (const unsigned short*)&lv;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float w = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(lp[e])))));
                        sum[e] += bf16_to_f32(f32_to_bf16_rne(w * bf16_to_f32(xp[e])));
                    }
                }
            }
            uint4 yv;
            unsigned short* yp = (unsigned short*)&yv;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                yp[e] = f32_to_bf16_rne(sum[e] / streams);
            }
            ((uint4*)y)[i] = yv;
        }
    } else if (i < mix_count) {
        unsigned long long base = (unsigned long long)(i / hidden) * hidden * streams + i % hidden;
        float sum = 0.0f;
        for (unsigned int s = 0; s < streams; ++s) {
            unsigned long long j = base + s * hidden;
            float w = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(logits[j])))));
            sum += bf16_to_f32(f32_to_bf16_rne(w * bf16_to_f32(x[j])));
        }
        y[i] = f32_to_bf16_rne(sum / streams);
    }
    if (i < inj_count) {
        float v = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(inj[i]) / streams));
        inj[i] = f32_to_bf16_rne(2.0f / (1.0f + expf(-v)));
    }
}

// Fuses `mix_mean_and_inject` (hidden=2048, streams=4) + `quantize_act_fp8_block128` bit-for-bit.
// Grid = (n * 2, 1, 1), Block = (256, 1, 1) (8 warps/block = 1024 cols/block; 2 blocks/token).
extern "C" __global__ void mix_mean_inject_and_quant_fp8(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ logits,
    unsigned short* __restrict__ y_bf16,
    unsigned short* __restrict__ inj,
    unsigned char* __restrict__ y_fp8,
    float* __restrict__ act_scales,
    unsigned int num_tokens
) {
    unsigned int blk = blockIdx.x * 8u + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31u;
    if (blk < num_tokens * 16u) {
        unsigned int tok = blk >> 4;
        unsigned int col = (blk & 15u) * 128u + lane * 4u;
        unsigned long long base_tok = (unsigned long long)tok * 8192ull + col;
        float sum[4] = {};
        #pragma unroll
        for (unsigned int s = 0; s < 4u; ++s) {
            uint2 xv = *(const uint2*)(x + base_tok + (unsigned long long)s * 2048ull);
            uint2 lv = *(const uint2*)(logits + base_tok + (unsigned long long)s * 2048ull);
            unsigned short xp[4] = {
                (unsigned short)(xv.x & 0xFFFFu),
                (unsigned short)(xv.x >> 16),
                (unsigned short)(xv.y & 0xFFFFu),
                (unsigned short)(xv.y >> 16),
            };
            unsigned short lp[4] = {
                (unsigned short)(lv.x & 0xFFFFu),
                (unsigned short)(lv.x >> 16),
                (unsigned short)(lv.y & 0xFFFFu),
                (unsigned short)(lv.y >> 16),
            };
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float w = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(lp[e])))));
                sum[e] += bf16_to_f32(f32_to_bf16_rne(w * bf16_to_f32(xp[e])));
            }
        }
        unsigned short ys[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            ys[e] = f32_to_bf16_rne(sum[e] / 4.0f);
        }
        unsigned long long out_off = (unsigned long long)blk * 128ull + (unsigned long long)lane * 4u;
        *(uint2*)(y_bf16 + out_off) = make_uint2(
            (unsigned int)ys[0] | ((unsigned int)ys[1] << 16),
            (unsigned int)ys[2] | ((unsigned int)ys[3] << 16)
        );
        float v0 = bf16_to_f32(ys[0]);
        float v1 = bf16_to_f32(ys[1]);
        float v2 = bf16_to_f32(ys[2]);
        float v3 = bf16_to_f32(ys[3]);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
        }
        float block_scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
        if (lane == 0u) {
            act_scales[blk] = block_scale;
        }
        unsigned int b0 = f32_to_e4m3fn_rne(fminf(fmaxf(v0 / block_scale, -448.0f), 448.0f));
        unsigned int b1 = f32_to_e4m3fn_rne(fminf(fmaxf(v1 / block_scale, -448.0f), 448.0f));
        unsigned int b2 = f32_to_e4m3fn_rne(fminf(fmaxf(v2 / block_scale, -448.0f), 448.0f));
        unsigned int b3 = f32_to_e4m3fn_rne(fminf(fmaxf(v3 / block_scale, -448.0f), 448.0f));
        *(unsigned int*)(y_fp8 + out_off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < num_tokens * 4u) {
        float v = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(inj[i]) / 4.0f));
        inj[i] = f32_to_bf16_rne(2.0f / (1.0f + expf(-v)));
    }
}

// Fuses `inject_residual` (in-place on `residual_inout`) + 4-stream `qwen_rms_warp32` bit-for-bit with register caching (`group = 2048`, `streams = 4`).
// Grid = (cdiv(total_groups, 8), 1, 1), Block = (256, 1, 1).
extern "C" __global__ void residual_and_rms_warp32(
    unsigned short* __restrict__ residual_inout,
    const unsigned short* __restrict__ block,
    const unsigned short* __restrict__ inj_weights,
    const unsigned short* __restrict__ w_norm,
    unsigned short* __restrict__ norm_out,
    unsigned int total_groups,
    unsigned int norm_width,
    float eps
) {
    unsigned int grp = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (grp >= total_groups) return;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int tok = grp >> 2;
    unsigned long long base = (unsigned long long)grp * 2048ull;
    unsigned long long wbase = base % (unsigned long long)norm_width;
    unsigned long long bbase = (unsigned long long)tok * 2048ull;
    float w_inj = bf16_to_f32(inj_weights[grp]);

    uint2 mid_reg[16];
    float a[4] = {};
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        unsigned int j = (unsigned int)it * 128u + lane * 4u;
        uint2 rv = *(const uint2*)(residual_inout + base + j);
        uint2 bv = *(const uint2*)(block + bbase + j);
        unsigned short rs[4] = {
            (unsigned short)(rv.x & 0xFFFFu),
            (unsigned short)(rv.x >> 16),
            (unsigned short)(rv.y & 0xFFFFu),
            (unsigned short)(rv.y >> 16),
        };
        unsigned short bs[4] = {
            (unsigned short)(bv.x & 0xFFFFu),
            (unsigned short)(bv.x >> 16),
            (unsigned short)(bv.y & 0xFFFFu),
            (unsigned short)(bv.y >> 16),
        };
        unsigned short ms[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float inj = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(bs[v]) * w_inj));
            unsigned short m = f32_to_bf16_rne(bf16_to_f32(rs[v]) + inj);
            ms[v] = m;
            float fv = bf16_to_f32(m);
            a[v] += fv * fv;
        }
        uint2 mv = make_uint2(
            (unsigned int)ms[0] | ((unsigned int)ms[1] << 16),
            (unsigned int)ms[2] | ((unsigned int)ms[3] << 16)
        );
        mid_reg[it] = mv;
        *(uint2*)(residual_inout + base + j) = mv;
    }

    float s = a[0] + a[1] + a[2] + a[3];
    for (int stride = 16; stride > 0; stride >>= 1) {
        s += __shfl_down_sync(0xFFFFFFFFu, s, stride);
    }
    float s0 = __shfl_sync(0xFFFFFFFFu, s, 0);
    float scale = rsqrtf(__fadd_rn(s0 / 2048.0f, eps));

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        unsigned int j = (unsigned int)it * 128u + lane * 4u;
        uint2 wv = *(const uint2*)(w_norm + wbase + j);
        *(uint2*)(norm_out + base + j) = qwen_rms_norm_pack4(mid_reg[it], wv, make_uint2(0u, 0u), scale, 0);
    }
}

// Fuses `inject_residual` (in-place on `residual_inout[4 * 2048]`) + exact 128-thread `qwen_rms` for M=1 decode.
// Grid = (4 * rows, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void residual_and_rms_m1(
    unsigned short* __restrict__ residual_inout,
    const unsigned short* __restrict__ block,
    const unsigned short* __restrict__ inj_weights,
    const unsigned short* __restrict__ w_norm,
    unsigned short* __restrict__ norm_out,
    unsigned int norm_width,
    float eps
) {
    __shared__ float sums[128];
    unsigned int grp = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base = grp * 2048u;
    unsigned int wbase = base % norm_width;
    block += (grp >> 2) * 2048u;
    float w_inj = bf16_to_f32(inj_weights[grp]);

    uint2 mid_reg[4];
    float a[4] = {};
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        unsigned int j = (unsigned int)it * 512u + tid * 4u;
        uint2 rv = *(const uint2*)(residual_inout + base + j);
        uint2 bv = *(const uint2*)(block + j);
        unsigned short rs[4] = {
            (unsigned short)(rv.x & 0xFFFFu),
            (unsigned short)(rv.x >> 16),
            (unsigned short)(rv.y & 0xFFFFu),
            (unsigned short)(rv.y >> 16),
        };
        unsigned short bs[4] = {
            (unsigned short)(bv.x & 0xFFFFu),
            (unsigned short)(bv.x >> 16),
            (unsigned short)(bv.y & 0xFFFFu),
            (unsigned short)(bv.y >> 16),
        };
        unsigned short ms[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float inj = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(bs[v]) * w_inj));
            unsigned short m = f32_to_bf16_rne(bf16_to_f32(rs[v]) + inj);
            ms[v] = m;
            float fv = bf16_to_f32(m);
            a[v] += fv * fv;
        }
        uint2 mv = make_uint2(
            (unsigned int)ms[0] | ((unsigned int)ms[1] << 16),
            (unsigned int)ms[2] | ((unsigned int)ms[3] << 16)
        );
        mid_reg[it] = mv;
        *(uint2*)(residual_inout + base + j) = mv;
    }
    sums[tid] = a[0] + a[1] + a[2] + a[3];
    __syncthreads();
    for (unsigned int stride = 64u; stride > 0u; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float scale = rsqrtf(__fadd_rn(sums[0] / 2048.0f, eps));
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        unsigned int j = (unsigned int)it * 512u + tid * 4u;
        uint2 wv = *(const uint2*)(w_norm + wbase + j);
        *(uint2*)(norm_out + base + j) = qwen_rms_norm_pack4(mid_reg[it], wv, make_uint2(0u, 0u), scale, 0);
    }
}

extern "C" __global__ void inject_residual_inplace(
    unsigned short* residual_inout,
    const unsigned short* __restrict__ block,
    const unsigned short* __restrict__ weights,
    unsigned int count,
    unsigned int h,
    unsigned int streams
) {
    if ((h & 7u) == 0u && (((unsigned long long)residual_inout | (unsigned long long)block) & 15ull) == 0ull) {
        unsigned int iv = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int hv = h >> 3;
        unsigned int countv = count >> 3;
        if (iv >= countv) return;
        unsigned int row_stream = iv / hv;
        unsigned int tok = row_stream / streams;
        uint4 rv = ((const uint4*)residual_inout)[iv];
        uint4 bv = ((const uint4*)block)[(unsigned long long)tok * hv + (iv % hv)];
        float w = bf16_to_f32(weights[row_stream]);
        const unsigned short* rp = (const unsigned short*)&rv;
        const unsigned short* bp = (const unsigned short*)&bv;
        uint4 ov;
        unsigned short* op = (unsigned short*)&ov;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float inj = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(bp[e]) * w));
            op[e] = f32_to_bf16_rne(bf16_to_f32(rp[e]) + inj);
        }
        ((uint4*)residual_inout)[iv] = ov;
        return;
    }
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = bf16_to_f32(block[(i / h / streams) * h + i % h]);
    float injection = bf16_to_f32(f32_to_bf16_rne(v * bf16_to_f32(weights[i / h])));
    residual_inout[i] = f32_to_bf16_rne(bf16_to_f32(residual_inout[i]) + injection);
}

extern "C" __global__ void inject_residual(const unsigned short* residual, const unsigned short* block,
    const unsigned short* weights, unsigned short* out, unsigned int count, unsigned int h, unsigned int streams) {
    if ((h & 7u) == 0u && (((unsigned long long)residual | (unsigned long long)block | (unsigned long long)out) & 15ull) == 0ull) {
        unsigned int iv = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int hv = h >> 3;
        unsigned int countv = count >> 3;
        if (iv >= countv) return;
        unsigned int row_stream = iv / hv;
        unsigned int tok = row_stream / streams;
        uint4 rv = ((const uint4*)residual)[iv];
        uint4 bv = ((const uint4*)block)[(unsigned long long)tok * hv + (iv % hv)];
        float w = bf16_to_f32(weights[row_stream]);
        const unsigned short* rp = (const unsigned short*)&rv;
        const unsigned short* bp = (const unsigned short*)&bv;
        uint4 ov;
        unsigned short* op = (unsigned short*)&ov;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float inj = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(bp[e]) * w));
            op[e] = f32_to_bf16_rne(bf16_to_f32(rp[e]) + inj);
        }
        ((uint4*)out)[iv] = ov;
        return;
    }
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    float v=bf16_to_f32(block[(i/h/streams)*h+i%h]);
    float injection=bf16_to_f32(f32_to_bf16_rne(v*bf16_to_f32(weights[i/h])));
    out[i]=f32_to_bf16_rne(bf16_to_f32(residual[i])+injection);
}

// Fused routed weighted reduction + shared-expert sigmoid gating + residual addition in BF16.
extern "C" __global__ void moe_weighted_sum_merge_bf16(
    const unsigned short* __restrict__ down_bf16,
    const unsigned short* __restrict__ top_k_weights_bf16,
    const unsigned short* __restrict__ shared_out,
    const unsigned short* __restrict__ gate_logits,
    unsigned short* __restrict__ out_bf16,
    unsigned int num_tokens,
    unsigned int top_k,
    unsigned int hidden_dim
) {
    unsigned int t = blockIdx.y;
    if (t >= num_tokens) return;
    float g = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(gate_logits[t])))));
    if ((hidden_dim & 7u) == 0u
        && (((unsigned long long)down_bf16 | (unsigned long long)shared_out | (unsigned long long)out_bf16) & 15ull) == 0ull) {
        unsigned int hv = hidden_dim >> 3;
        unsigned int jv = blockIdx.x * blockDim.x + threadIdx.x;
        if (jv >= hv) return;
        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (top_k == 8u) {
            #pragma unroll
            for (unsigned int k = 0u; k < 8u; ++k) {
                unsigned long long slot = (unsigned long long)t * 8ull + k;
                float w = bf16_to_f32(top_k_weights_bf16[slot]);
                uint4 dv = ((const uint4*)down_bf16)[slot * hv + jv];
                const unsigned short* dp = (const unsigned short*)&dv;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sum[e] += bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(dp[e]) * w));
                }
            }
        } else {
            for (unsigned int k = 0u; k < top_k; ++k) {
                unsigned long long slot = (unsigned long long)t * top_k + k;
                float w = bf16_to_f32(top_k_weights_bf16[slot]);
                uint4 dv = ((const uint4*)down_bf16)[slot * hv + jv];
                const unsigned short* dp = (const unsigned short*)&dv;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sum[e] += bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(dp[e]) * w));
                }
            }
        }
        unsigned long long out_v = (unsigned long long)t * hv + jv;
        uint4 sv = ((const uint4*)shared_out)[out_v];
        const unsigned short* sp = (const unsigned short*)&sv;
        uint4 ov;
        unsigned short* op = (unsigned short*)&ov;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float routed = bf16_to_f32(f32_to_bf16_rne(sum[e]));
            float gated = bf16_to_f32(f32_to_bf16_rne(g * bf16_to_f32(sp[e])));
            op[e] = f32_to_bf16_rne(routed + gated);
        }
        ((uint4*)out_bf16)[out_v] = ov;
        return;
    }
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hidden_dim) return;
    float sum = 0.0f;
    for (unsigned int k = 0u; k < top_k; ++k) {
        unsigned long long slot = (unsigned long long)t * top_k + k;
        float d = bf16_to_f32(down_bf16[slot * hidden_dim + h]);
        float w = bf16_to_f32(top_k_weights_bf16[slot]);
        sum += bf16_to_f32(f32_to_bf16_rne(d * w));
    }
    unsigned long long idx = (unsigned long long)t * hidden_dim + h;
    float routed = bf16_to_f32(f32_to_bf16_rne(sum));
    float gated = bf16_to_f32(f32_to_bf16_rne(g * bf16_to_f32(shared_out[idx])));
    out_bf16[idx] = f32_to_bf16_rne(routed + gated);
}

// Fused shared-expert sigmoid gating and addition with routed expert output.
extern "C" __global__ void merge_routed_shared_bf16(
    const unsigned short* __restrict__ routed,
    const unsigned short* __restrict__ shared_out,
    const unsigned short* __restrict__ gate_logits,
    unsigned short* __restrict__ out_bf16,
    unsigned int num_tokens,
    unsigned int hidden_dim
) {
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (t >= num_tokens || h >= hidden_dim) {
        return;
    }
    unsigned long long idx = (unsigned long long)t * hidden_dim + h;
    float g = bf16_to_f32(f32_to_bf16_rne(1.0f / (1.0f + expf(-bf16_to_f32(gate_logits[t])))));
    float v = bf16_to_f32(shared_out[idx]);
    float gated = bf16_to_f32(f32_to_bf16_rne(g * v));
    out_bf16[idx] = f32_to_bf16_rne(bf16_to_f32(routed[idx]) + gated);
}

extern "C" __global__ void add_bf16(const unsigned short* a,const unsigned short* b,
    unsigned short* out,unsigned int count) {
    if ((count & 7u) == 0u && (((unsigned long long)a | (unsigned long long)b | (unsigned long long)out) & 15ull) == 0ull) {
        unsigned int iv = blockIdx.x * blockDim.x + threadIdx.x;
        if (iv >= (count >> 3)) return;
        uint4 av = ((const uint4*)a)[iv];
        uint4 bv = ((const uint4*)b)[iv];
        const unsigned short* ap = (const unsigned short*)&av;
        const unsigned short* bp = (const unsigned short*)&bv;
        uint4 ov;
        unsigned short* op = (unsigned short*)&ov;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            op[e] = f32_to_bf16_rne(bf16_to_f32(ap[e]) + bf16_to_f32(bp[e]));
        }
        ((uint4*)out)[iv] = ov;
        return;
    }
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) out[i]=f32_to_bf16_rne(bf16_to_f32(a[i])+bf16_to_f32(b[i]));
}

// Single-block argmax and finiteness check over one BF16 vocabulary row.
// Writes meta[0..4] = { float_as_uint(best), best_id, bad_count, 0 }.
extern "C" __global__ void vocab_max_argmax_bf16(
    const unsigned short* __restrict__ logits,
    unsigned int vocab,
    unsigned int* __restrict__ meta
) {
    __shared__ float s_val[32];
    __shared__ unsigned int s_id[32];
    __shared__ unsigned int s_bad[32];

    float best = -__int_as_float(0x7f800000);
    unsigned int best_id = 0xFFFFFFFFu;
    unsigned int bad = 0u;

    for (unsigned int i = threadIdx.x; i < vocab; i += blockDim.x) {
        unsigned short bits = logits[i];
        if ((bits & 0x7F80u) == 0x7F80u) {
            bad += 1u;
            continue;
        }
        float v = bf16_to_f32(bits);
        if (v > best || (v == best && i < best_id)) {
            best = v;
            best_id = i;
        }
    }

    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best, offset);
        unsigned int oid = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
        unsigned int obad = __shfl_down_sync(0xFFFFFFFFu, bad, offset);
        bad += obad;
        if (ov > best || (ov == best && oid < best_id)) {
            best = ov;
            best_id = oid;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best;
        s_id[warp] = best_id;
        s_bad[warp] = bad;
    }
    __syncthreads();

    if (warp == 0u) {
        best = s_val[lane];
        best_id = s_id[lane];
        bad = s_bad[lane];
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best, offset);
            unsigned int oid = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
            unsigned int obad = __shfl_down_sync(0xFFFFFFFFu, bad, offset);
            bad += obad;
            if (ov > best || (ov == best && oid < best_id)) {
                best = ov;
                best_id = oid;
            }
        }
        if (lane == 0u) {
            meta[0] = __float_as_uint(best);
            meta[1] = best_id;
            meta[2] = bad;
            meta[3] = 0u;
        }
    }
}

// Collect all `(id, logit / temperature)` candidates passing `min_p` into `buf[4..]`.
// Exact IEEE-754 RNE division/addition ensures bit-identical thresholds with CPU Rust.
__device__ __forceinline__ void vocab_filter_min_p_impl(
    const unsigned short* __restrict__ logits,
    unsigned int vocab,
    unsigned int* __restrict__ buf,
    float temperature,
    float ln_min_p,
    unsigned int max_out
) {
    if (buf[2] != 0u) {
        return;
    }
    float best_scaled = __fdiv_rn(__uint_as_float(buf[0]), temperature);
    float floor_val = __fadd_rn(best_scaled, ln_min_p);
    unsigned int stride = gridDim.x * blockDim.x;
    if ((vocab & 7u) == 0u && (((unsigned long long)logits) & 15ull) == 0ull) {
        unsigned int v8 = vocab >> 3;
        for (unsigned int iv = blockIdx.x * blockDim.x + threadIdx.x; iv < v8; iv += stride) {
            uint4 lv = ((const uint4*)logits)[iv];
            const unsigned short* lp = (const unsigned short*)&lv;
            unsigned int base_i = iv << 3;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float scaled = __fdiv_rn(bf16_to_f32(lp[e]), temperature);
                if (scaled >= floor_val) {
                    unsigned int slot = atomicAdd(&buf[3], 1u);
                    if (slot < max_out) {
                        buf[4u + slot] = base_i + (unsigned int)e;
                        buf[4u + max_out + slot] = __float_as_uint(scaled);
                    }
                }
            }
        }
    } else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
            float scaled = __fdiv_rn(bf16_to_f32(logits[i]), temperature);
            if (scaled >= floor_val) {
                unsigned int slot = atomicAdd(&buf[3], 1u);
                if (slot < max_out) {
                    buf[4u + slot] = i;
                    buf[4u + max_out + slot] = __float_as_uint(scaled);
                }
            }
        }
    }
}

extern "C" __global__ void vocab_filter_min_p_bf16(
    const unsigned short* __restrict__ logits,
    unsigned int vocab,
    unsigned int* __restrict__ buf,
    float temperature,
    float ln_min_p,
    unsigned int max_out
) {
    vocab_filter_min_p_impl(logits, vocab, buf, temperature, ln_min_p, max_out);
}

// Grid = (128, rows, 1). `buf` holds `4 + 2 * max_out` words per row.
extern "C" __global__ void vocab_filter_step_rows(
    const unsigned short* __restrict__ logits,
    unsigned int vocab,
    unsigned int* __restrict__ buf,
    const StepRows* __restrict__ d,
    unsigned int max_out
) {
    unsigned int q = blockIdx.y;
    if (d->min_p[q] == 0u) return;
    vocab_filter_min_p_impl(
        logits + (unsigned long long)q * vocab, vocab, buf + q * (4u + 2u * max_out),
        d->temperature[q], d->ln_min_p[q], max_out
    );
}

// Phase 1 of 128-CTA vectorized vocab argmax + finiteness check.
// Grid = (128, rows, 1), Block = (256, 1, 1), writes 3 u32 words per CTA into `part`.
extern "C" __global__ void vocab_max_part_bf16(
    const unsigned short* __restrict__ logits,
    unsigned int vocab,
    unsigned int* __restrict__ part
) {
    logits += (unsigned long long)blockIdx.y * vocab;
    part += blockIdx.y * gridDim.x * 3u;
    __shared__ float s_val[8];
    __shared__ unsigned int s_id[8];
    __shared__ unsigned int s_bad[8];

    float best = -__int_as_float(0x7f800000);
    unsigned int best_id = 0xFFFFFFFFu;
    unsigned int bad = 0u;
    unsigned int stride = gridDim.x * blockDim.x;

    if ((vocab & 7u) == 0u && (((unsigned long long)logits) & 15ull) == 0ull) {
        unsigned int v8 = vocab >> 3;
        for (unsigned int iv = blockIdx.x * blockDim.x + threadIdx.x; iv < v8; iv += stride) {
            uint4 lv = ((const uint4*)logits)[iv];
            const unsigned short* lp = (const unsigned short*)&lv;
            unsigned int base_i = iv << 3;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned short bits = lp[e];
                if ((bits & 0x7F80u) == 0x7F80u) {
                    bad += 1u;
                } else {
                    float v = bf16_to_f32(bits);
                    unsigned int idx = base_i + (unsigned int)e;
                    if (v > best || (v == best && idx < best_id)) {
                        best = v;
                        best_id = idx;
                    }
                }
            }
        }
    } else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
            unsigned short bits = logits[i];
            if ((bits & 0x7F80u) == 0x7F80u) {
                bad += 1u;
            } else {
                float v = bf16_to_f32(bits);
                if (v > best || (v == best && i < best_id)) {
                    best = v;
                    best_id = i;
                }
            }
        }
    }

    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best, offset);
        unsigned int oid = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
        unsigned int obad = __shfl_down_sync(0xFFFFFFFFu, bad, offset);
        bad += obad;
        if (oid != 0xFFFFFFFFu && (best_id == 0xFFFFFFFFu || ov > best || (ov == best && oid < best_id))) {
            best = ov;
            best_id = oid;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best;
        s_id[warp] = best_id;
        s_bad[warp] = bad;
    }
    __syncthreads();

    if (warp == 0u) {
        best = (lane < 8u) ? s_val[lane] : -__int_as_float(0x7f800000);
        best_id = (lane < 8u) ? s_id[lane] : 0xFFFFFFFFu;
        bad = (lane < 8u) ? s_bad[lane] : 0u;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best, offset);
            unsigned int oid = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
            unsigned int obad = __shfl_down_sync(0xFFFFFFFFu, bad, offset);
            bad += obad;
            if (oid != 0xFFFFFFFFu && (best_id == 0xFFFFFFFFu || ov > best || (ov == best && oid < best_id))) {
                best = ov;
                best_id = oid;
            }
        }
        if (lane == 0u) {
            unsigned int p = blockIdx.x * 3u;
            part[p + 0u] = __float_as_uint(best);
            part[p + 1u] = best_id;
            part[p + 2u] = bad;
        }
    }
}

// Phase 2 of vectorized vocab argmax: reduces partial triples into `meta[0..3]`.
// Grid = (rows, 1, 1), Block = (128, 1, 1). `stride` is the distance between rows in `meta`.
extern "C" __global__ void vocab_max_final(
    const unsigned int* __restrict__ part,
    unsigned int num_parts,
    unsigned int* __restrict__ meta,
    unsigned int stride
) {
    part += blockIdx.x * num_parts * 3u;
    meta += blockIdx.x * stride;
    __shared__ float s_val[4];
    __shared__ unsigned int s_id[4];
    __shared__ unsigned int s_bad[4];

    unsigned int tid = threadIdx.x;
    float best = (tid < num_parts) ? __uint_as_float(part[tid * 3u + 0u]) : -__int_as_float(0x7f800000);
    unsigned int best_id = (tid < num_parts) ? part[tid * 3u + 1u] : 0xFFFFFFFFu;
    unsigned int bad = (tid < num_parts) ? part[tid * 3u + 2u] : 0u;

    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best, offset);
        unsigned int oid = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
        unsigned int obad = __shfl_down_sync(0xFFFFFFFFu, bad, offset);
        bad += obad;
        if (oid != 0xFFFFFFFFu && (best_id == 0xFFFFFFFFu || ov > best || (ov == best && oid < best_id))) {
            best = ov;
            best_id = oid;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best;
        s_id[warp] = best_id;
        s_bad[warp] = bad;
    }
    __syncthreads();

    if (warp == 0u) {
        best = (lane < 4u) ? s_val[lane] : -__int_as_float(0x7f800000);
        best_id = (lane < 4u) ? s_id[lane] : 0xFFFFFFFFu;
        bad = (lane < 4u) ? s_bad[lane] : 0u;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best, offset);
            unsigned int oid = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
            unsigned int obad = __shfl_down_sync(0xFFFFFFFFu, bad, offset);
            bad += obad;
            if (oid != 0xFFFFFFFFu && (best_id == 0xFFFFFFFFu || ov > best || (ov == best && oid < best_id))) {
                best = ov;
                best_id = oid;
            }
        }
        if (lane == 0u) {
            meta[0] = __float_as_uint(best);
            meta[1] = best_id;
            meta[2] = bad;
            meta[3] = 0u;
        }
    }
}

__device__ __forceinline__ float bf16_dot8_u4(uint4 xv, uint4 wv) {
    float s0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu)) * bf16_to_f32((unsigned short)(wv.x & 0xFFFFu));
    float s1 = bf16_to_f32((unsigned short)(xv.x >> 16)) * bf16_to_f32((unsigned short)(wv.x >> 16));
    float s2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu)) * bf16_to_f32((unsigned short)(wv.y & 0xFFFFu));
    float s3 = bf16_to_f32((unsigned short)(xv.y >> 16)) * bf16_to_f32((unsigned short)(wv.y >> 16));
    float s4 = bf16_to_f32((unsigned short)(xv.z & 0xFFFFu)) * bf16_to_f32((unsigned short)(wv.z & 0xFFFFu));
    float s5 = bf16_to_f32((unsigned short)(xv.z >> 16)) * bf16_to_f32((unsigned short)(wv.z >> 16));
    float s6 = bf16_to_f32((unsigned short)(xv.w & 0xFFFFu)) * bf16_to_f32((unsigned short)(wv.w & 0xFFFFu));
    float s7 = bf16_to_f32((unsigned short)(xv.w >> 16)) * bf16_to_f32((unsigned short)(wv.w >> 16));
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

template <int ROWS_PER_WARP>
__device__ __forceinline__ void bf16_gemv_m1_impl(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    unsigned int n_dim,
    unsigned int k_dim
) {
    extern __shared__ __align__(16) unsigned short sx[];
    unsigned int k_vec = k_dim >> 3;
    const uint4* xv_glob = (const uint4*)x;
    uint4* sx_vec = (uint4*)sx;
    for (unsigned int i = threadIdx.x; i < k_vec; i += blockDim.x) {
        sx_vec[i] = xv_glob[i];
    }
    __syncthreads();

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps_per_cta = blockDim.x >> 5;
    unsigned int n_base = (blockIdx.x * warps_per_cta + warp_id) * (unsigned int)ROWS_PER_WARP;
    if (n_base >= n_dim) return;

    float acc[ROWS_PER_WARP] = {};
    unsigned int num_steps = k_dim >> 8;
    if (n_base + (unsigned int)ROWS_PER_WARP <= n_dim) {
        const uint4* wr[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            wr[r] = (const uint4*)(w + (unsigned long long)(n_base + (unsigned int)r) * k_dim);
        }
        if (k_dim == 2048u) {
            #pragma unroll
            for (unsigned int step = 0u; step < 8u; ++step) {
                unsigned int col8 = step * 32u + lane;
                uint4 xv = sx_vec[col8];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    acc[r] += bf16_dot8_u4(xv, wr[r][col8]);
                }
            }
        } else if (k_dim == 4096u) {
            #pragma unroll 8
            for (unsigned int step = 0u; step < 16u; ++step) {
                unsigned int col8 = step * 32u + lane;
                uint4 xv = sx_vec[col8];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    acc[r] += bf16_dot8_u4(xv, wr[r][col8]);
                }
            }
        } else {
            #pragma unroll 4
            for (unsigned int step = 0u; step < num_steps; ++step) {
                unsigned int col8 = step * 32u + lane;
                uint4 xv = sx_vec[col8];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    acc[r] += bf16_dot8_u4(xv, wr[r][col8]);
                }
            }
        }
    } else {
        #pragma unroll 4
        for (unsigned int step = 0u; step < num_steps; ++step) {
            unsigned int col8 = step * 32u + lane;
            uint4 xv = sx_vec[col8];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                unsigned int row = n_base + (unsigned int)r;
                if (row < n_dim) {
                    uint4 wv = ((const uint4*)(w + (unsigned long long)row * k_dim))[col8];
                    acc[r] += bf16_dot8_u4(xv, wv);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float sum = warp_sum(acc[r]);
        if (lane == 0u) {
            unsigned int row = n_base + (unsigned int)r;
            if (row < n_dim) {
                y[row] = f32_to_bf16_rne(sum);
            }
        }
    }
}

extern "C" __global__ void bf16_gemv_m1_r1(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    unsigned int n_dim,
    unsigned int k_dim
) {
    bf16_gemv_m1_impl<1>(x, w, y, n_dim, k_dim);
}

extern "C" __global__ void bf16_gemv_m1_r2(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    unsigned int n_dim,
    unsigned int k_dim
) {
    bf16_gemv_m1_impl<2>(x, w, y, n_dim, k_dim);
}

extern "C" __global__ void bf16_gemv_m1_r4(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    unsigned int n_dim,
    unsigned int k_dim
) {
    bf16_gemv_m1_impl<4>(x, w, y, n_dim, k_dim);
}

// `y[M, N] = x[M, K] @ w[N, K]^T` for a few rows. Each weight is read once for a tile of `M`
// rows of `x`, and every row gets exactly the sums of `bf16_gemv_m1_impl`.
// Grid = (cdiv(rows, M), cdiv(N, warps * ROWS_PER_WARP), 1), dynamic shared memory = 2 * M * K.
template <int ROWS_PER_WARP, int M>
__device__ __forceinline__ void bf16_gemv_rows_impl(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    unsigned int n_dim,
    unsigned int k_dim,
    unsigned int rows
) {
    extern __shared__ __align__(16) unsigned short sx[];
    unsigned int k_vec = k_dim >> 3;
    unsigned int q0 = blockIdx.x * (unsigned int)M;
    uint4* sx_vec = (uint4*)sx;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        // A tile may be short. Its missing rows repeat the last one and are not written.
        unsigned int q = min(q0 + (unsigned int)m, rows - 1u);
        const uint4* from = (const uint4*)x + (unsigned long long)q * k_vec;
        for (unsigned int i = threadIdx.x; i < k_vec; i += blockDim.x) {
            sx_vec[(unsigned int)m * k_vec + i] = from[i];
        }
    }
    __syncthreads();

    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_base =
        (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * (unsigned int)ROWS_PER_WARP;
    if (n_base >= n_dim) return;
    const uint4* wr[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        unsigned int row = min(n_base + (unsigned int)r, n_dim - 1u);
        wr[r] = (const uint4*)(w + (unsigned long long)row * k_dim);
    }
    float acc[M][ROWS_PER_WARP] = {};
    unsigned int num_steps = k_dim >> 8;
    #pragma unroll 4
    for (unsigned int step = 0u; step < num_steps; ++step) {
        unsigned int col8 = step * 32u + lane;
        uint4 xv[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) xv[m] = sx_vec[(unsigned int)m * k_vec + col8];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            uint4 wv = wr[r][col8];
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[m][r] += bf16_dot8_u4(xv[m], wv);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float sum = warp_sum(acc[m][r]);
            unsigned int q = q0 + (unsigned int)m, row = n_base + (unsigned int)r;
            if (lane == 0u && q < rows && row < n_dim) {
                y[(unsigned long long)q * n_dim + row] = f32_to_bf16_rne(sum);
            }
        }
    }
}

#define BF16_GEMV_ROWS(NAME, R, M) \
extern "C" __global__ void NAME( \
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w, \
    unsigned short* __restrict__ y, unsigned int n_dim, unsigned int k_dim, unsigned int rows \
) { bf16_gemv_rows_impl<R, M>(x, w, y, n_dim, k_dim, rows); }
BF16_GEMV_ROWS(bf16_gemv_rows2_r1, 1, 2)
BF16_GEMV_ROWS(bf16_gemv_rows2_r2, 2, 2)
BF16_GEMV_ROWS(bf16_gemv_rows2_r4, 4, 2)
BF16_GEMV_ROWS(bf16_gemv_rows4_r1, 1, 4)
BF16_GEMV_ROWS(bf16_gemv_rows4_r2, 2, 4)
BF16_GEMV_ROWS(bf16_gemv_rows4_r4, 4, 4)

// Fused M=1 shared_gate + shared_up + SwiGLU + shared_logit (1 CTA/4 rows + 1 CTA for logit).
// Grid = (cdiv(inter_dim, 4) + 1, rows, 1), Block = (128, 1, 1), shared_mem_bytes = hidden_dim * 2.
extern "C" __global__ void bf16_m1_shared_gate_up_swiglu_logit(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w_gate,
    const unsigned short* __restrict__ w_up,
    const unsigned short* __restrict__ w_logit,
    unsigned short* __restrict__ mid_out,
    unsigned short* __restrict__ logit_out,
    unsigned int inter_dim,
    unsigned int hidden_dim
) {
    extern __shared__ __align__(16) unsigned short sx[];
    x += blockIdx.y * hidden_dim;
    mid_out += blockIdx.y * inter_dim;
    logit_out += blockIdx.y;
    unsigned int k_vec = hidden_dim >> 3;
    const uint4* xv_glob = (const uint4*)x;
    uint4* sx_vec = (uint4*)sx;
    for (unsigned int i = threadIdx.x; i < k_vec; i += blockDim.x) {
        sx_vec[i] = xv_glob[i];
    }
    __syncthreads();

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int gate_blocks = (inter_dim + 3u) >> 2;
    if (blockIdx.x < gate_blocks) {
        unsigned int row = blockIdx.x * 4u + warp_id;
        if (row >= inter_dim) return;
        const uint4* wg_row = (const uint4*)(w_gate + (unsigned long long)row * hidden_dim);
        const uint4* wu_row = (const uint4*)(w_up + (unsigned long long)row * hidden_dim);
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        if (hidden_dim == 2048u) {
            #pragma unroll
            for (unsigned int step = 0u; step < 8u; ++step) {
                unsigned int col8 = step * 32u + lane;
                uint4 xv = sx_vec[col8];
                g_acc += bf16_dot8_u4(xv, wg_row[col8]);
                u_acc += bf16_dot8_u4(xv, wu_row[col8]);
            }
        } else {
            unsigned int num_steps = hidden_dim >> 8;
            for (unsigned int step = 0u; step < num_steps; ++step) {
                unsigned int col8 = step * 32u + lane;
                uint4 xv = sx_vec[col8];
                g_acc += bf16_dot8_u4(xv, wg_row[col8]);
                u_acc += bf16_dot8_u4(xv, wu_row[col8]);
            }
        }
        float g_sum = warp_sum(g_acc);
        float u_sum = warp_sum(u_acc);
        if (lane == 0u) {
            mid_out[row] = bf16_swiglu(g_sum, u_sum);
        }
    } else if (warp_id == 0u) {
        const uint4* wl_row = (const uint4*)w_logit;
        float l_acc = 0.0f;
        if (hidden_dim == 2048u) {
            #pragma unroll
            for (unsigned int step = 0u; step < 8u; ++step) {
                unsigned int col8 = step * 32u + lane;
                l_acc += bf16_dot8_u4(sx_vec[col8], wl_row[col8]);
            }
        } else {
            unsigned int num_steps = hidden_dim >> 8;
            for (unsigned int step = 0u; step < num_steps; ++step) {
                unsigned int col8 = step * 32u + lane;
                l_acc += bf16_dot8_u4(sx_vec[col8], wl_row[col8]);
            }
        }
        float l_sum = warp_sum(l_acc);
        if (lane == 0u) {
            logit_out[0] = f32_to_bf16_rne(l_sum);
        }
    }
}
"#;
