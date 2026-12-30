//! Header-free CUDA C++ kernels compiled dynamically via NVRTC for Step 0 validation.
//!
//! Avoids `#include <stdint.h>` or `<cuda_bf16.h>` so NVRTC compiles cleanly in memory on
//! minimal Ubuntu server installations without requiring `-I/usr/local/cuda/include` flags.

pub const STEP0_CUDA_SRC: &str = r#"
// One thread per block exchanges naturally aligned 32-bit flags. The producer
// barrier gathers all payload writes before release. The consumer barrier
// propagates the acquire to the other threads before they read the payload.
__device__ __forceinline__ unsigned int load_acquire_sys(const unsigned int* addr) {
    unsigned int val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ void store_release_sys(unsigned int* addr, unsigned int val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ unsigned int f32_to_bf16_rne(float val) {
    unsigned int bits = __float_as_uint(val);
    unsigned int rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return (bits + rounding_bias) >> 16;
}

// -----------------------------------------------------------------------------
// Benchmark 2A: Legacy Host-Staged Bounce Helper Kernel (1 block x 256 threads)
// -----------------------------------------------------------------------------
extern "C" __global__ void bounce_add_one_8kb(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int count
) {
    unsigned int tid = threadIdx.x;
    for (unsigned int i = tid; i < count; i += blockDim.x) {
        dst[i] = src[i] + 1.0f;
    }
}

// -----------------------------------------------------------------------------
// Benchmark 2B: Zero-Copy UVA Mapped Ring-Buffer Ping-Pong (8 KiB = 2048 floats)
// Launch with 1 block x 256 threads concurrently on GPU 0 (master) & GPU 1 (worker).
// Each side owns a dedicated 128B-isolated status word and checks the partner's
// status word while spinning so neither timeout clobbers the other's first fault.
// -----------------------------------------------------------------------------
extern "C" __global__ void uva_ping_master_8kb(
    unsigned char* ring_base,
    unsigned int seq_off,
    unsigned int ack_off,
    unsigned int master_status_off,
    unsigned int worker_status_off,
    unsigned int req_off,
    unsigned int resp_off,
    float* local_verify_out,
    unsigned int num_iters,
    unsigned long long timeout_cycles
) {
    unsigned int tid = threadIdx.x;
    unsigned int* seq_ptr = (unsigned int*)(ring_base + seq_off);
    const unsigned int* ack_ptr = (const unsigned int*)(ring_base + ack_off);
    unsigned int* master_status_ptr = (unsigned int*)(ring_base + master_status_off);
    const unsigned int* worker_status_ptr = (const unsigned int*)(ring_base + worker_status_off);
    volatile float* req_f = (volatile float*)(ring_base + req_off);
    const volatile float* resp_f = (const volatile float*)(ring_base + resp_off);

    // 2048 floats across 256 threads => 8 floats per thread
    float vals[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        vals[k] = (float)(tid + (unsigned int)k * 256u) * 0.25f;
    }

    __shared__ unsigned int aborted;
    if (tid == 0) {
        aborted = 0u;
    }
    __syncthreads();

    for (unsigned int i = 0u; i < num_iters; ++i) {
        unsigned int iter = i + 1u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            req_f[tid + (unsigned int)k * 256u] = vals[k];
        }
        __syncthreads();

        if (tid == 0) {
            store_release_sys(seq_ptr, iter);

            unsigned long long start = clock64();
            while (load_acquire_sys(ack_ptr) != iter) {
                if (load_acquire_sys(worker_status_ptr) != 0u) {
                    aborted = 1u;
                    break;
                }
                if ((clock64() - start) > timeout_cycles) {
                    store_release_sys(master_status_ptr, 1u); // 1 = GPU 0 master timeout
                    aborted = 1u;
                    break;
                }
            }
        }
        __syncthreads();
        if (aborted != 0u) {
            return;
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = resp_f[tid + (unsigned int)k * 256u];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        local_verify_out[tid + (unsigned int)k * 256u] = vals[k];
    }
}

extern "C" __global__ void uva_pong_worker_8kb(
    unsigned char* ring_base,
    unsigned int seq_off,
    unsigned int ack_off,
    unsigned int master_status_off,
    unsigned int worker_status_off,
    unsigned int req_off,
    unsigned int resp_off,
    unsigned int num_iters,
    unsigned long long timeout_cycles
) {
    unsigned int tid = threadIdx.x;
    const unsigned int* seq_ptr = (const unsigned int*)(ring_base + seq_off);
    unsigned int* ack_ptr = (unsigned int*)(ring_base + ack_off);
    const unsigned int* master_status_ptr = (const unsigned int*)(ring_base + master_status_off);
    unsigned int* worker_status_ptr = (unsigned int*)(ring_base + worker_status_off);
    const volatile float* req_f = (const volatile float*)(ring_base + req_off);
    volatile float* resp_f = (volatile float*)(ring_base + resp_off);

    __shared__ unsigned int aborted;
    if (tid == 0) {
        aborted = 0u;
    }
    __syncthreads();

    for (unsigned int i = 0u; i < num_iters; ++i) {
        unsigned int iter = i + 1u;
        if (tid == 0) {
            unsigned long long start = clock64();
            while (load_acquire_sys(seq_ptr) != iter) {
                if (load_acquire_sys(master_status_ptr) != 0u) {
                    aborted = 1u;
                    break;
                }
                if ((clock64() - start) > timeout_cycles) {
                    store_release_sys(worker_status_ptr, 2u); // 2 = GPU 1 worker timeout
                    aborted = 1u;
                    break;
                }
            }
        }
        __syncthreads();
        if (aborted != 0u) {
            return;
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int idx = tid + (unsigned int)k * 256u;
            float v = req_f[idx];
            resp_f[idx] = v + 1.0f;
        }
        __syncthreads();

        if (tid == 0) {
            store_release_sys(ack_ptr, iter);
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Benchmark 3: Qwen4 Engram (`per_layer_token_embd`) INT4 Gather + BF16 Dequant
// Row format (ROW_STRIDE = 1408 B = 11 x 128B sectors, HIDDEN_DIM = 2560):
//   - Bytes [0..1280):   1280 packed uint8 (2x symmetric INT4 nibbles, zero-point 8)
//   - Bytes [1280..1360): 20 FP32 group scales (group_size = 128)
// Grid = (batch_rows, 1, 1), Block = (256, 1, 1)
// GPU 1 returns either coalesced 128-bit BF16 vectors or packed INT4 rows via UVA.
// -----------------------------------------------------------------------------
enum {
    HIDDEN_DIM = 2560,
    PACKED_BYTES = HIDDEN_DIM / 2,
    PACKED_U32_WORDS = PACKED_BYTES / 4,
    NUM_SCALES = HIDDEN_DIM / 128,
    WIRE_BYTES = PACKED_BYTES + NUM_SCALES * sizeof(float),
    WIRE_VEC4 = WIRE_BYTES / 16,
    BF16_VEC4 = (HIDDEN_DIM * 2) / 16,
    ROW_STRIDE = 1408
};

__device__ __forceinline__ unsigned int dequant_byte_pair(unsigned char packed, float scale) {
    int q0 = (int)(packed & 0x0Fu) - 8;
    int q1 = (int)(packed >> 4) - 8;
    unsigned int b0 = f32_to_bf16_rne((float)q0 * scale);
    unsigned int b1 = f32_to_bf16_rne((float)q1 * scale);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ void dequant_row(
    const unsigned char* row_base,
    unsigned short* out_row
) {
    const unsigned int* packed_words = (const unsigned int*)row_base;
    const float* scales = (const float*)(row_base + PACKED_BYTES);
    uint4* out4 = (uint4*)out_row;

    // 320 uint32 packed words -> 320 uint4 (16-byte) stores of 8 BF16 elements each.
    // 16 words = 128 elements = 1 scale group, so (vec_idx >> 4) is the exact scale index.
    for (unsigned int vec_idx = threadIdx.x; vec_idx < PACKED_U32_WORDS; vec_idx += blockDim.x) {
        unsigned int w = packed_words[vec_idx];
        float scale = scales[vec_idx >> 4];

        uint4 dst;
        dst.x = dequant_byte_pair((unsigned char)(w & 0xFFu), scale);
        dst.y = dequant_byte_pair((unsigned char)((w >> 8) & 0xFFu), scale);
        dst.z = dequant_byte_pair((unsigned char)((w >> 16) & 0xFFu), scale);
        dst.w = dequant_byte_pair((unsigned char)((w >> 24) & 0xFFu), scale);
        out4[vec_idx] = dst;
    }
}

extern "C" __global__ void engram_int4_gather_dequant_bf16(
    const unsigned char* __restrict__ table_gddr7,
    const unsigned int* __restrict__ uva_row_indices,
    unsigned short* __restrict__ uva_bf16_out,
    unsigned int num_table_rows
) {
    unsigned long long row = uva_row_indices[blockIdx.x] % num_table_rows;
    dequant_row(table_gddr7 + row * ROW_STRIDE, uva_bf16_out + (unsigned long long)blockIdx.x * HIDDEN_DIM);
}

extern "C" __global__ void engram_gather_packed_int4(
    const unsigned char* __restrict__ table_gddr7,
    const unsigned int* __restrict__ uva_row_indices,
    unsigned char* __restrict__ uva_packed_out,
    unsigned int num_table_rows
) {
    unsigned long long row = uva_row_indices[blockIdx.x] % num_table_rows;
    const uint4* src = (const uint4*)(table_gddr7 + row * ROW_STRIDE);
    uint4* dst = (uint4*)(uva_packed_out + (unsigned long long)blockIdx.x * WIRE_BYTES);
    for (unsigned int i = threadIdx.x; i < WIRE_VEC4; i += blockDim.x) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void gpu0_dequant_uva_int4(
    const unsigned char* __restrict__ uva_packed_in,
    unsigned short* __restrict__ gpu0_vram_dst
) {
    dequant_row(
        uva_packed_in + (unsigned long long)blockIdx.x * WIRE_BYTES,
        gpu0_vram_dst + (unsigned long long)blockIdx.x * HIDDEN_DIM
    );
}

// Synthetic initializer so GPU 1 populates its own GDDR7 table in milliseconds.
// Encodes the full 32-bit row ID in bytes [0..4) with an exact power-of-two scale[0]
// so distinct row IDs always produce distinct BF16 vectors.
extern "C" __global__ void init_engram_table_gddr7(
    unsigned char* table_gddr7,
    unsigned long long total_rows
) {
    unsigned long long row = blockIdx.x;
    if (row >= total_rows) return;

    unsigned char* row_base = table_gddr7 + row * (unsigned long long)ROW_STRIDE;
    float* scales = (float*)(row_base + PACKED_BYTES);

    for (unsigned int i = threadIdx.x; i < PACKED_BYTES; i += blockDim.x) {
        if (i < 4u) {
            row_base[i] = (unsigned char)(((unsigned int)row >> (i * 8u)) & 0xFFu);
        } else {
            unsigned int h = (unsigned int)(row * 2654435761ull) ^ (i * 2246822519u);
            row_base[i] = (unsigned char)((h >> 8) & 0xFFu);
        }
    }
    if (threadIdx.x == 0) {
        scales[0] = 0.125f;
    } else if (threadIdx.x < NUM_SCALES) {
        scales[threadIdx.x] = 0.03125f * (float)((row + threadIdx.x) % 7ull + 1ull);
    }
    // The host mirror copies the complete row, including alignment padding.
    if (threadIdx.x < ROW_STRIDE - WIRE_BYTES) {
        row_base[WIRE_BYTES + threadIdx.x] = 0;
    }
}

// Consumer kernel on GPU 0 verifying it can ingest the BF16 vectors streamed by GPU 1.
extern "C" __global__ void gpu0_consume_uva_bf16(
    const unsigned short* __restrict__ uva_bf16_in,
    unsigned short* __restrict__ gpu0_vram_dst
) {
    unsigned long long row_elems = (unsigned long long)blockIdx.x * HIDDEN_DIM;
    const uint4* src = (const uint4*)(uva_bf16_in + row_elems);
    uint4* dst = (uint4*)(gpu0_vram_dst + row_elems);
    for (unsigned int i = threadIdx.x; i < BF16_VEC4; i += blockDim.x) {
        dst[i] = src[i];
    }
}
"#;
