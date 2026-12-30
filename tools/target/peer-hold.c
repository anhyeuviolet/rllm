// Holds memory on the one card that its container sees, until it is told to stop: the stand-in for
// another process on the peer card (RLLM_PEER_HOLD_MIB of
// server.sh). It takes N MiB with cuMemAlloc, writes them so that the driver backs every page, says
// "PEER HOLD ready mib=N" and sleeps. SIGTERM or SIGINT frees it all and ends with 0.
//
//   peer-hold N
//
// Built in the build image with the driver API only (no runtime library): libcuda.so.1 comes from
// the driver of the host, through --gpus.
#include <cuda.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(const char *what, CUresult status) {
    const char *name = NULL;
    cuGetErrorName(status, &name);
    fprintf(stderr, "peer-hold: %s: %s\n", what, name ? name : "unknown error");
    return 1;
}

int main(int argc, char **argv) {
    // Threads made by the driver inherit this mask. A signal during setup stays pending.
    sigset_t stop;
    sigemptyset(&stop);
    sigaddset(&stop, SIGTERM);
    sigaddset(&stop, SIGINT);
    if (sigprocmask(SIG_BLOCK, &stop, NULL) != 0) {
        perror("peer-hold: sigprocmask");
        return 1;
    }

    char *end = NULL;
    long mib = argc == 2 ? strtol(argv[1], &end, 10) : -1;
    if (argc != 2 || *end != '\0' || mib <= 0) {
        fprintf(stderr, "usage: peer-hold MIB (a whole number above 0)\n");
        return 2;
    }

    CUresult status;
    CUdevice device;
    CUcontext context;
    CUdeviceptr held;
    size_t bytes = (size_t)mib << 20;
    if ((status = cuInit(0)) != CUDA_SUCCESS) return fail("cuInit", status);
    if ((status = cuDeviceGet(&device, 0)) != CUDA_SUCCESS) return fail("cuDeviceGet", status);
    if ((status = cuDevicePrimaryCtxRetain(&context, device)) != CUDA_SUCCESS)
        return fail("cuDevicePrimaryCtxRetain", status);
    if ((status = cuCtxSetCurrent(context)) != CUDA_SUCCESS) return fail("cuCtxSetCurrent", status);
    if ((status = cuMemAlloc(&held, bytes)) != CUDA_SUCCESS) return fail("cuMemAlloc", status);
    if ((status = cuMemsetD8(held, 0x5a, bytes)) != CUDA_SUCCESS) return fail("cuMemsetD8", status);
    if ((status = cuCtxSynchronize()) != CUDA_SUCCESS) return fail("cuCtxSynchronize", status);
    size_t free_bytes = 0, total_bytes = 0;
    cuMemGetInfo(&free_bytes, &total_bytes);
    printf("PEER HOLD ready mib=%ld free_mib=%zu total_mib=%zu\n", mib, free_bytes >> 20, total_bytes >> 20);
    fflush(stdout);
    int received;
    int error = sigwait(&stop, &received);
    cuMemFree(held);
    cuDevicePrimaryCtxRelease(device);
    printf("PEER HOLD freed\n");
    if (error) {
        fprintf(stderr, "peer-hold: sigwait: %s\n", strerror(error));
        return 1;
    }
    return 0;
}
