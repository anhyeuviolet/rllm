
// How keys and values lie in the cache, see kv_format.rs. A block is the 256 values of one head
// of one token, and block `token * 2 + head` of the keys or of the values has one place for
// each head. A format is three functions over a `Kv`:
//
//   kv_put8   writes a block. All 32 lanes of a warp call it, each with the eight values from
//             `lane * 8` on. It uses no shared memory.
//   kv_get8   reads the eight values from `lane * 8` on, as BF16 pairs. Nobody else need call.
//   kv_get    reads one value of a block.
//
// The host defines the format and KV_BESIDE, the bytes from the keys of a layer to the array of
// what lies beside its blocks. That distance is the same for every layer and session.
struct Kv {
    unsigned char* data;
    unsigned char* beside; // of block 0 of these keys or values. The two take turns.
};
__device__ __forceinline__ Kv kv_keys(const unsigned short* keys) {
    Kv a = {(unsigned char*)keys, (unsigned char*)keys + KV_BESIDE};
    return a;
}

#ifdef KV_BF16
// The bytes are the values, so a kernel may also copy them by its own means.
#define KV_PLAIN 1
#define KV_BESIDE_BYTES 0

__device__ __forceinline__ void kv_put8(Kv a, size_t block, int lane, uint4 x) {
    *(uint4*)(a.data + block * 512 + lane * 16) = x;
}
__device__ __forceinline__ uint4 kv_get8(Kv a, size_t block, int lane) {
    return *(const uint4*)(a.data + block * 512 + lane * 16);
}
__device__ __forceinline__ unsigned short kv_get(Kv a, size_t block, int i) {
    return ((const unsigned short*)a.data)[block * 256 + i];
}
#endif

#ifdef KV_FP8
// E4M3 values under one BF16 scale a block, bit for bit as tools/target/ref/fp8_codec.py.
#define KV_BESIDE_BYTES 2

__device__ __forceinline__ void kv_put8(Kv a, size_t block, int lane, uint4 x) {
    unsigned int w[4] = {x.x, x.y, x.z, x.w};
    // Magnitudes compare like integers, and NaN is above all of them.
    unsigned int top = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) top = max(top, max(w[i] & 0x7FFFu, (w[i] >> 16) & 0x7FFFu));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
    bool bad = top >= 0x7F80u;
    unsigned int scale = 0x3F80u;
    if (bad) scale = 0x7FC0u;
    else if (top != 0) scale = max((unsigned int)f32_to_bf16_rne(__fdiv_rn(bf16_to_f32(top), 448.f)), 0x0080u);
    if (lane == 0) *(unsigned short*)(a.beside + block * 4) = (unsigned short)scale;
    // By the rounded scale. A product with its reciprocal gives other bits.
    float by = bf16_to_f32(scale);
    unsigned int codes[2] = {0x7F7F7F7Fu, 0x7F7F7F7Fu};
    if (!bad) {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            unsigned int c0 = f32_to_e4m3fn_rne(__fdiv_rn(bf16_to_f32(w[i * 2] & 0xFFFFu), by));
            unsigned int c1 = f32_to_e4m3fn_rne(__fdiv_rn(bf16_to_f32(w[i * 2] >> 16), by));
            unsigned int c2 = f32_to_e4m3fn_rne(__fdiv_rn(bf16_to_f32(w[i * 2 + 1] & 0xFFFFu), by));
            unsigned int c3 = f32_to_e4m3fn_rne(__fdiv_rn(bf16_to_f32(w[i * 2 + 1] >> 16), by));
            codes[i] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        }
    }
    *(uint2*)(a.data + block * 256 + lane * 8) = make_uint2(codes[0], codes[1]);
}

// BF16(value * scale) for the codes in bytes 1 and 3 of `at`. `scale` holds the scale twice.
__device__ __forceinline__ unsigned int kv_fp8_pair(unsigned int at, unsigned int scale) {
    // Read as BF16, the exponent of E4M3 stands for 2^120 times less, also below its normals.
    unsigned int small = (at & 0x80008000u) | ((at >> 4) & 0x07F007F0u);
#if __CUDA_ARCH__ >= 800
    // Each rounds once, and the first is exact. Adding -0 keeps the sign of a zero.
    unsigned int value, y;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(small), "r"(0x7B807B80u), "r"(0x80008000u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(y) : "r"(value), "r"(scale), "r"(0x80008000u));
    return y;
#else
    float s = bf16_to_f32(scale & 0xFFFFu), up = __int_as_float(0x7B800000);
    unsigned int y0 = f32_to_bf16_rne(__fmul_rn(__fmul_rn(bf16_to_f32(small & 0xFFFFu), up), s));
    unsigned int y1 = f32_to_bf16_rne(__fmul_rn(__fmul_rn(bf16_to_f32(small >> 16), up), s));
    return y0 | (y1 << 16);
#endif
}

// A block with the scale NaN reads as 0x7FC0, whatever its bits. The card would give another NaN.
__device__ __forceinline__ uint4 kv_get8(Kv a, size_t block, int lane) {
    // Two lanes share a load, so whoever asks for both in a row pays for one.
    uint4 both = *(const uint4*)(a.data + block * 256 + (lane >> 1) * 16);
    uint2 c = (lane & 1) ? make_uint2(both.z, both.w) : make_uint2(both.x, both.y);
    unsigned int scale = *(const unsigned short*)(a.beside + block * 4);
    bool bad = scale == 0x7FC0u;
    scale |= scale << 16;
    uint4 x = make_uint4(
        kv_fp8_pair(((c.x & 0x00FFu) << 8) | ((c.x & 0xFF00u) << 16), scale),
        kv_fp8_pair(((c.x >> 8) & 0xFF00u) | (c.x & 0xFF000000u), scale),
        kv_fp8_pair(((c.y & 0x00FFu) << 8) | ((c.y & 0xFF00u) << 16), scale),
        kv_fp8_pair(((c.y >> 8) & 0xFF00u) | (c.y & 0xFF000000u), scale)
    );
    return bad ? make_uint4(scale, scale, scale, scale) : x;
}
__device__ __forceinline__ unsigned short kv_get(Kv a, size_t block, int i) {
    // As kv_get8 for the pair that holds the value. Its three other pairs cost as much each.
    unsigned int c = *(const unsigned short*)(a.data + block * 256 + (i & ~1));
    unsigned int scale = *(const unsigned short*)(a.beside + block * 4);
    unsigned int pair = kv_fp8_pair(((c & 0x00FFu) << 8) | ((c & 0xFF00u) << 16), scale | (scale << 16));
    return scale == 0x7FC0u ? 0x7FC0u : (unsigned short)(pair >> ((i & 1) * 16));
}
#endif

#if defined(KV_FP4) || defined(KV_FP4B)
// E2M1 values, two in a byte, under one E4M3 scale for every 16, bit for bit as
// tools/target/ref/fp4_codec.py. The two formats differ in how the scale is chosen and in nothing
// that a read can see.
#define KV_BESIDE_BYTES 16
// The scale of 16 values with NaN or infinity among them.
#define KV_FP4_BAD 0x7Fu
#ifdef KV_FP4B
// How many scales below the first are tried.
#define KV_FP4_BELOW 3
#else
#define KV_FP4_BELOW 0
#endif

// The value of an E4M3 code from 0 to 0x7E. Read as F32, its exponent stands for 2^120 times less,
// also below its normals, so the product is exact.
__device__ __forceinline__ float kv_fp4_scale(unsigned int code) {
    return __fmul_rn(__uint_as_float(code << 20), __uint_as_float(0x7B800000u));
}

#if KV_FP4_BELOW > 0
// The sum of the squared errors of 16 values under a scale: of the eight of this lane one after the
// other, and then of both lanes. No step may be fused but the one that says so: its product is exact.
__device__ __forceinline__ float kv_fp4_error(const float* x, float scale) {
    // At a tie either neighbour gives the same square, so here the reciprocal will do.
    float over = __fdiv_rn(1.f, scale), sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float y = fminf(__fmul_rn(x[i], over), 6.f);
        // Steps of a half below 2, of one below 4, of two above.
        float steps = y < 2.f ? 2.f : y < 4.f ? 1.f : 0.5f, step = y < 2.f ? 0.5f : y < 4.f ? 1.f : 2.f;
        float value = __fmul_rn(rintf(__fmul_rn(y, steps)), step);
        float d = __fmaf_rn(-value, scale, x[i]);
        d = __fmul_rn(d, d);
        sum = i == 0 ? d : __fadd_rn(sum, d);
    }
    return __fadd_rn(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, 1));
}
#endif

__device__ __forceinline__ void kv_put8(Kv a, size_t block, int lane, uint4 x) {
    unsigned int w[4] = {x.x, x.y, x.z, x.w};
    // Magnitudes compare like integers, and NaN is above all of them.
    unsigned int top = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) top = max(top, max(w[i] & 0x7FFFu, (w[i] >> 16) & 0x7FFFu));
    // Lanes 2n and 2n + 1 hold the 16 values of a scale.
    top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
    bool bad = top >= 0x7F80u;
    float size[8];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        size[i * 2] = bf16_to_f32(w[i] & 0x7FFFu);
        size[i * 2 + 1] = bf16_to_f32((w[i] >> 16) & 0x7FFFu);
    }
    unsigned int scale = max((unsigned int)f32_to_e4m3fn_rne(__fdiv_rn(bf16_to_f32(top), 6.f)), 1u);
#if KV_FP4_BELOW > 0
    // Whatever this finds for a bad group is not used.
    unsigned int first = min(scale, 0x7Eu);
    float least = kv_fp4_error(size, kv_fp4_scale(first));
    #pragma unroll
    for (unsigned int step = 1; step <= KV_FP4_BELOW; step++) {
        // Below the smallest scale it is that one again, which is not better than itself.
        unsigned int code = first > step ? first - step : 1u;
        float now = kv_fp4_error(size, kv_fp4_scale(code));
        if (now < least) {
            least = now;
            scale = code;
        }
    }
#endif
    // A product with the reciprocal would send some ties the wrong way.
    float by = kv_fp4_scale(scale);
    unsigned int codes = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float y = fminf(__fdiv_rn(size[i], by), 6.f);
        // Steps of a half below 2, of one below 4, of two above. A tie goes to an even number of
        // steps, which is an even code in all three.
        unsigned int code = (unsigned int)rintf(__fmul_rn(y, y < 2.f ? 2.f : y < 4.f ? 1.f : 0.5f));
        code += y < 2.f ? 0u : y < 4.f ? 2u : 4u;
        code |= (w[i >> 1] >> ((i & 1) * 16 + 12)) & 8u;
        codes |= code << (i * 4);
    }
    *(unsigned int*)(a.data + block * 128 + lane * 4) = bad ? 0u : codes;
    if ((lane & 1) == 0) {
        a.beside[block * 32 + (lane >> 1)] = (unsigned char)(bad ? KV_FP4_BAD : top == 0 ? 0u : scale);
    }
}

// Four bytes of the eight in `high` and `low`, chosen by the four lowest halves of a byte in `at`.
// With the top bit of such a half the byte is the sign of the chosen one, eight times.
__device__ __forceinline__ unsigned int kv_prmt(unsigned int low, unsigned int high, unsigned int at) {
    unsigned int y;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(low), "r"(high), "r"(at));
    return y;
}

// BF16(value * scale) for the four codes in the low half of `codes`. `scale` holds the scale twice.
__device__ __forceinline__ uint2 kv_fp4_four(unsigned int codes, unsigned int scale) {
    // The codes choose the bytes of 0, 0.5, 1, 1.5, 2, 3, 4 and 6 in BF16. No fetch from memory.
    unsigned int at = codes & 0x7777u;
    unsigned int high = kv_prmt(0x3F3F3F00u, 0x40404040u, at);
    unsigned int low = kv_prmt(0xC0800000u, 0xC0804000u, at);
    // 0xFF for a code with a sign, else 0x80. Its lowest bit goes to the top of the byte.
    high |= (kv_prmt(0x80808080u, 0x80808080u, codes) << 7) & 0x80808080u;
    unsigned int x0 = kv_prmt(low, high, 0x5140u), x1 = kv_prmt(low, high, 0x7362u);
    // 2 by 4 significant bits: exact.
#if __CUDA_ARCH__ >= 800
    // Adding -0 keeps the sign of a zero.
    uint2 y;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(y.x) : "r"(x0), "r"(scale), "r"(0x80008000u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(y.y) : "r"(x1), "r"(scale), "r"(0x80008000u));
    return y;
#else
    float s = bf16_to_f32(scale & 0xFFFFu);
    unsigned int y[2] = {x0, x1};
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        unsigned int first = __float_as_uint(__fmul_rn(bf16_to_f32(y[i] & 0xFFFFu), s));
        unsigned int second = __float_as_uint(__fmul_rn(bf16_to_f32(y[i] >> 16), s));
        y[i] = (first >> 16) | (second & 0xFFFF0000u);
    }
    return make_uint2(y[0], y[1]);
#endif
}

// 16 values with the scale NaN read as 0x7FC0, whatever their codes.
__device__ __forceinline__ uint4 kv_get8(Kv a, size_t block, int lane) {
    // Two lanes share both loads, so whoever asks for both in a row pays for one.
    uint2 both = *(const uint2*)(a.data + block * 128 + (lane >> 1) * 8);
    unsigned int codes = (lane & 1) ? both.y : both.x;
    unsigned int code = a.beside[block * 32 + (lane >> 1)];
    // A scale has four significant bits, so its lower half in F32 is empty.
    unsigned int scale = __float_as_uint(kv_fp4_scale(code));
    scale |= scale >> 16;
    uint2 x = kv_fp4_four(codes, scale), y = kv_fp4_four(codes >> 16, scale);
    unsigned int nan = 0x7FC07FC0u;
    return code == KV_FP4_BAD ? make_uint4(nan, nan, nan, nan) : make_uint4(x.x, x.y, y.x, y.y);
}
__device__ __forceinline__ unsigned short kv_get(Kv a, size_t block, int i) {
    unsigned int c = (unsigned int)a.data[block * 128 + (i >> 1)] >> ((i & 1) * 4);
    // A load of all scales of the block at once is slower: which one is not known until it runs.
    unsigned int code = a.beside[block * 32 + (i >> 4)];
    // As kv_fp4_scale: read as F32, the exponent of E2M1 stands for 2^126 times less.
    float size = __fmul_rn(__uint_as_float((c & 7u) << 22), __uint_as_float(0x7E800000u));
    unsigned int x = __float_as_uint(__fmul_rn(size, kv_fp4_scale(code))) >> 16;
    return code == KV_FP4_BAD ? 0x7FC0u : (unsigned short)(x | ((c & 8u) << 12));
}
#endif

__device__ __forceinline__ Kv kv_values(const unsigned short* keys, const unsigned short* values) {
    Kv a = {(unsigned char*)values, (unsigned char*)keys + KV_BESIDE + KV_BESIDE_BYTES};
    return a;
}
