// One block per 128 x 128 tile of the draft head. Done once before timing.
extern "C" __global__ void pack_head(const unsigned short* src, unsigned char* dst, float* scales) {
    int tile = blockIdx.x, col = (tile % 16) * 128, row = (tile / 16) * 128;
    int lane = threadIdx.x;
    int base = (row + lane / 128) * 2048 + col + lane % 128;
    float peak = 0;
    for (int i = 0; i < 64; ++i)
        peak = fmaxf(peak, fabsf(bf16_to_f32(src[base + i * 4096])));
    __shared__ float peaks[256];
    peaks[lane] = peak;
    __syncthreads();
    for (int i = 128; i; i /= 2) {
        if (lane < i) peaks[lane] = fmaxf(peaks[lane], peaks[lane+i]);
        __syncthreads();
    }
    float scale = peaks[0] > 0 ? peaks[0] / 448.f : 1.f;
    if (!lane) scales[tile] = scale;
    for (int i = 0; i < 64; ++i) {
        int at = base + i * 4096;
        dst[at] = f32_to_e4m3fn_rne(bf16_to_f32(src[at]) / scale);
    }
}

// Greedy choice from sample_rows. A round starts on a group boundary.
// Keep all selected full groups and append just the new open position.
extern "C" __global__ void advance_draft(const unsigned* samples, unsigned* tokens,
    StepRows* next, int* picks, int stride, int offset, int budget, int more) {
    int r = threadIdx.x;
    unsigned id = samples[r * stride + 1];
    tokens[offset + r] = samples[r * stride + 2] ? ~0u : id;
    if (more) {
        next->id[r] = id < 248320 ? id : 0;
        int pos = next->past[r];
        picks[r * (budget + 3) + budget + pos % 4] = pos;
    }
}
