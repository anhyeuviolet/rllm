// Each hidden row of a step to the place where it waits for the MTP layer, if it has one.
// Grid = (rows, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void keep_rows(
    const unsigned short* __restrict__ x, const unsigned long long* __restrict__ places
) {
    unsigned short* to = (unsigned short*)places[blockIdx.x];
    if (!to) return;
    for (int i = threadIdx.x; i < 8192; i += 256) to[i] = x[(size_t)blockIdx.x * 8192 + i];
}
