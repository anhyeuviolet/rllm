// Window and commit kernels are defined with the plain PLE kernels so their
// BF16 rounding and history layout remain identical.

// Window form. History is kept in registers and remains untouched until commit.
extern "C" __global__ void ple_conv_window_rows(const B* x, const B* w, const StepRows* d,
    const unsigned long long* state, B* gated) {
    int g = blockIdx.y, n = d->count[g];
    if (n == 0) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    B h[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) h[j] = ((const B*)state[g])[9 * c + j];
    unsigned long long at = (unsigned long long)d->first[g] * 8192ull;
    for (int t = 0; t < n; ++t) {
        unsigned long long i = at + (unsigned long long)t * 8192ull + c;
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 3; ++j) sum += f(w[4 * c + j]) * f(h[3 * j]);
        float z = rounded(sum + f(w[4 * c + 3]) * f(x[i]));
        float silu = rounded(z / (1.f + expf(-z)));
        gated[i] = b(f(gated[i]) + silu);
        #pragma unroll
        for (int j = 0; j < 8; ++j) h[j] = h[j + 1];
        h[8] = x[i];
    }
}

// Commit the first k normalized inputs into the nine-entry PLE history.
extern "C" __global__ void ple_conv_commit_rows(const B* x, const StepRows* d,
    const unsigned long long* state, const int* accepted) {
    int g = blockIdx.y, n = accepted[g];
    if (n <= 0) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    B h[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) h[j] = ((const B*)state[g])[9 * c + j];
    unsigned long long at = (unsigned long long)d->first[g] * 8192ull;
    for (int t = 0; t < n; ++t) {
        B cur = x[at + (unsigned long long)t * 8192ull + c];
        #pragma unroll
        for (int j = 0; j < 8; ++j) h[j] = h[j + 1];
        h[8] = cur;
    }
    #pragma unroll
    for (int j = 0; j < 9; ++j) ((B*)state[g])[9 * c + j] = h[j];
}

