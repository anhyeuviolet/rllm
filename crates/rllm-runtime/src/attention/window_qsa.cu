// QSA kernels for speculative windows. The regular attention source is included before this
// file, so the index kernel below uses the same fused implementation and arithmetic.

// As qsa_index_rows, but save the tail and compressed group after every position. The journal
// has 1,152 BF16 words per row: 1,024 tail words followed by 128 compressed words.
// Grid = (rows, 1, 1), one block per group. Block = (128, 1, 1).
extern "C" __global__ void qsa_index_window_rows(
    const B* __restrict__ index, const B* __restrict__ ikn, const StepRows* __restrict__ d,
    const unsigned long long* __restrict__ state, B* __restrict__ journal, float eps
) {
    int g = blockIdx.x;
    for (int i = 0; i < d->count[g]; i++) {
        int t = d->first[g] + i;
        // The shared arrays of the position before this one are still being read.
        __syncthreads();
        qsa_index_fused_impl(index + t * 640, d->cos[t], d->sin[t], ikn, (B*)state[48 + g],
                             (B*)state[32 + g], d->past[t], eps);
        B* out = journal + (size_t)t * 1152;
        B* tail = (B*)state[48 + g];
        B* compressed = (B*)state[32 + g];
        int group = d->past[t] / 4;
        for (int off = threadIdx.x; off < 1024; off += 128) out[off] = tail[off];
        out[1024 + threadIdx.x] = compressed[(size_t)group * 128 + threadIdx.x];
    }
}

// Restore the state selected by d->count[g]. The journal entry is the state after the last
// accepted row, and its compressed group is placed at that row's group. Later groups remain
// stale until a later step writes them again.
// Grid = (groups, 1, 1), one block per group. Block = (128, 1, 1).
extern "C" __global__ void qsa_commit_rows(
    const StepRows* __restrict__ d, const unsigned long long* __restrict__ state,
    const B* __restrict__ journal
) {
    int g = blockIdx.x;
    int k = d->count[g];
    if (k <= 0) return;
    int t = d->first[g] + k - 1;
    int group = (d->past[d->first[g]] + k - 1) / 4;
    const B* src = journal + (size_t)t * 1152;
    B* tail = (B*)state[48 + g];
    B* compressed = (B*)state[32 + g];
    for (int off = threadIdx.x; off < 1024; off += 128) tail[off] = src[off];
    compressed[(size_t)group * 128 + threadIdx.x] = src[1024 + threadIdx.x];
}
