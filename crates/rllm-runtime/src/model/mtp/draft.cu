// The tokens that the next step of a draft reads: the best ones of `best_rows`, four words a row. A
// row whose logits were not finite reads token 0, and the host refuses what comes of it.
// One block, one thread per row.
extern "C" __global__ void next_ids(const unsigned int* best, unsigned int* ids, unsigned int vocab) {
    const unsigned int* row = best + threadIdx.x * 4;
    ids[threadIdx.x] = row[2] == 0 && row[1] < vocab ? row[1] : 0;
}
