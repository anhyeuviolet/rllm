// Optional acceptance probe. Enable driver callbacks only between the two
// calls in the single-threaded decode harness. Never call CUDA in a callback.
#include <cupti_callbacks.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

static CUpti_SubscriberHandle subscriber;
static atomic_int allocations;
static atomic_int launches;
static atomic_int synchronizations;

static void CUPTIAPI observe(void *user, CUpti_CallbackDomain domain,
                             CUpti_CallbackId id, const void *data) {
    (void)user;
    (void)id;
    const CUpti_CallbackData *event = data;
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API || event->callbackSite != CUPTI_API_ENTER)
        return;
    const char *name = event->functionName;
    if (!name)
        return;
    // Prefixes cover versioned entry points, per-thread streams, pitched,
    // managed, pinned, asynchronous and stream-ordered pool allocations.
#define PREFIX(s) (strncmp(name, s, sizeof(s) - 1) == 0)
    // A decode step is one launch of a recorded graph.
    if (PREFIX("cuLaunchKernel") || PREFIX("cuGraphLaunch")) {
        atomic_fetch_add(&launches, 1);
    } else if (PREFIX("cuStreamSynchronize") || PREFIX("cuCtxSynchronize") ||
               PREFIX("cuEventSynchronize")) {
        atomic_fetch_add(&synchronizations, 1);
    } else if (PREFIX("cuMemAlloc") || PREFIX("cuMemHostAlloc") ||
               PREFIX("cuMemCreate") || PREFIX("cuMemPoolCreate") ||
               PREFIX("cuMemAddressReserve") || PREFIX("cuArrayCreate") ||
               PREFIX("cuArray3DCreate") || PREFIX("cuMipmappedArrayCreate")) {
        atomic_fetch_add(&allocations, 1);
    }
#undef PREFIX
}

// Called serially, after initialization and before the first measured decode.
int rllm_alloc_start(void) {
    if (subscriber)
        return -1;
    atomic_store(&allocations, 0);
    atomic_store(&launches, 0);
    atomic_store(&synchronizations, 0);
    CUptiResult status = cuptiSubscribe(&subscriber, observe, NULL);
    if (status == CUPTI_SUCCESS) {
        status = cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
        if (status == CUPTI_SUCCESS)
            return 0;
        cuptiUnsubscribe(subscriber);
    }
    subscriber = NULL;
    fprintf(stderr, "CUPTI callback setup failed (%d)\n", (int)status);
    return -1;
}

int rllm_alloc_stop(void) {
    if (!subscriber || cuptiUnsubscribe(subscriber) != CUPTI_SUCCESS)
        return -1;
    subscriber = NULL;
    int calls = atomic_load(&allocations);
    int kernels = atomic_load(&launches);
    fprintf(stderr, "CUPTI launches=%d driver_allocation_calls=%d\n", kernels, calls);
    fprintf(stderr, "CUPTI host_sync_calls=%d\n", atomic_load(&synchronizations));
    // A disabled callback must never masquerade as zero allocations.
    return kernels > 0 ? calls : -1;
}
