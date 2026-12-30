// A row of BF16 logits with every token that may not come at the lowest finite value, which no draw
// takes. A value that is not finite stays: the draw then fails as it does without a mask.
// Grid = (128, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void keep_allowed(
    const unsigned short* __restrict__ logits, const unsigned int* __restrict__ allowed,
    unsigned short* __restrict__ out, unsigned int vocab
) {
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
        unsigned short bits = logits[i];
        bool stays = (allowed[i >> 5] >> (i & 31u) & 1u) || (bits & 0x7F80u) == 0x7F80u;
        out[i] = stays ? bits : (unsigned short)0xFF7Fu;
    }
}
