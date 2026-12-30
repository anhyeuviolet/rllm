// Replays on glibc what rllm-store-memory --trace wrote down: every allocation of the prefix store
// and its threads, in order, each on a thread of its own as in the server (the thread of the store, the
// copier, the bin).
//
//   gcc -O2 -pthread -o store-alloc-replay store-alloc-replay.c
//   ./store-alloc-replay TRACE [--madvise] [--trim] [--threshold BYTES] [--warm BYTES]
//
// --madvise     the bin gives the whole pages inside an array of at least 3 pages back with
//               madvise(MADV_DONTNEED) before it frees it (the fix chosen, prefix::empty_bin)
// --trim        malloc_trim(0) on the bin thread after each run of frees it makes (a fix not chosen)
// --threshold   mallopt(M_MMAP_THRESHOLD, BYTES) first: a fixed threshold, no dynamic one (not chosen)
// --warm        malloc, touch and free BYTES first, as the server frees large buffers while it loads
//
// Prints a ROW at every send: the store (its own count), RssAnon above the start, the part outside
// the store, and mallinfo2's hblkhd (mapped by glibc itself) and fordblks (free in its arenas).
#define _GNU_SOURCE
#include <gnu/libc-version.h>
#include <malloc.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

enum { ALLOC = 1, FREE = 2, REALLOC = 3, MARK = 4 };
enum { THREADS = 3, BIN = 2, COPIER = 1 };
typedef struct { uint64_t w[4]; } event_t;

// Recorded address -> replayed address and size; linear probing, backward-shift deletion. Its
// memory is mapped here, outside malloc, and touched once before the start.
#define SLOTS (1u << 20)
typedef struct { uint64_t key; void *p; size_t size; } slot_t;
static slot_t *table;

static size_t hash(uint64_t k) { return (size_t)((k >> 4) * 0x9E3779B97F4A7C15ull >> 44) & (SLOTS - 1); }
static slot_t *find(uint64_t k) {
    for (size_t i = hash(k);; i = (i + 1) & (SLOTS - 1)) {
        if (table[i].key == k) return &table[i];
        if (table[i].key == 0) return NULL;
    }
}
static long conflicts;
static void put(uint64_t k, void *p, size_t size) {
    size_t i = hash(k);
    while (table[i].key != 0 && table[i].key != k) i = (i + 1) & (SLOTS - 1);
    if (table[i].key == k) conflicts++;
    table[i] = (slot_t){k, p, size};
}
static void del(slot_t *s) {
    size_t i = (size_t)(s - table), j = i;
    table[i].key = 0;
    for (;;) {
        j = (j + 1) & (SLOTS - 1);
        if (table[j].key == 0) return;
        size_t h = hash(table[j].key);
        // Moves j into the hole at i unless its home lies cyclically in (i, j].
        if ((j > i && (h <= i || h > j)) || (j < i && (h <= i && h > j))) {
            table[i] = table[j];
            table[j].key = 0;
            i = j;
        }
    }
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// One job at a time for one thread.
typedef struct {
    sem_t go, done;
    const event_t *e;
    int trim;
    double took, trim_took;
} worker_t;
static worker_t workers[THREADS];

// --madvise: the bin gives the whole pages inside an array back before it frees it.
static int give_back;
static void give_pages_back(void *p, size_t size) {
    uintptr_t page = 4096, start = ((uintptr_t)p + page - 1) & ~(page - 1), end = ((uintptr_t)p + size) & ~(page - 1);
    if (end > start) madvise((void *)start, end - start, MADV_DONTNEED);
}

static void run(const event_t *e) {
    uint64_t op = e->w[0] & 0xff, tag = (e->w[0] >> 8) & 0xff, a = e->w[1], b = e->w[2], size = e->w[3];
    if (give_back && op == FREE && tag == BIN && size >= 3 * 4096) {
        slot_t *s = find(a);
        if (s) give_pages_back(s->p, s->size);
    }
    if (op == ALLOC) {
        void *p = malloc(size ? size : 1);
        if (!p) { perror("malloc"); exit(2); }
        memset(p, 0x5a, size);
        put(a, p, size);
    } else if (op == FREE) {
        slot_t *s = find(a);
        if (!s) { conflicts++; return; }
        free(s->p);
        del(s);
    } else if (op == REALLOC) {
        slot_t *s = find(a);
        if (!s) { conflicts++; return; }
        size_t old = s->size;
        void *q = realloc(s->p, size);
        if (!q) { perror("realloc"); exit(2); }
        if (size > old) memset((char *)q + old, 0x5a, size - old);
        del(s);
        put(b, q, size);
    }
}

static void *work(void *arg) {
    worker_t *w = arg;
    for (;;) {
        sem_wait(&w->go);
        if (!w->e) return NULL;
        double t = now();
        run(w->e);
        w->took = now() - t;
        w->trim_took = -1;
        if (w->trim) {
            t = now();
            malloc_trim(0);
            w->trim_took = now() - t;
        }
        sem_post(&w->done);
    }
}

static size_t rss_anon(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    size_t kib = 0;
    while (f && fgets(line, sizeof line, f))
        if (sscanf(line, "RssAnon: %zu", &kib) == 1) break;
    if (f) fclose(f);
    return kib << 10;
}

#define MIB(x) ((double)(x) / (1 << 20))

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static void times(const char *name, double *us, size_t n) {
    if (!n) { printf("TIME %s n=0\n", name); return; }
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += us[i];
    qsort(us, n, sizeof *us, cmp);
    printf("TIME %s n=%zu mean_us=%.1f p50_us=%.1f p95_us=%.1f max_us=%.1f\n", name, n, sum / n,
           us[n / 2], us[(size_t)((n - 1) * 0.95)], us[n - 1]);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "store-alloc-replay TRACE [--madvise] [--trim] [--threshold B] [--warm B]\n"); return 1; }
    int trim = 0;
    long threshold = 0, warm = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--trim")) trim = 1;
        else if (!strcmp(argv[i], "--madvise")) give_back = 1;
        else if (!strcmp(argv[i], "--threshold") && i + 1 < argc) threshold = atol(argv[++i]);
        else if (!strcmp(argv[i], "--warm") && i + 1 < argc) warm = atol(argv[++i]);
        else { fprintf(stderr, "unknown %s\n", argv[i]); return 1; }
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f) / sizeof(event_t);
    fseek(f, 0, SEEK_SET);
    event_t *events = mmap(NULL, n * sizeof(event_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (fread(events, sizeof(event_t), n, f) != n) { perror("read"); return 1; }
    fclose(f);
    table = mmap(NULL, SLOTS * sizeof(slot_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(table, 0, SLOTS * sizeof(slot_t));
    double *block_us = mmap(NULL, n * sizeof(double), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    double *state_us = mmap(NULL, n * sizeof(double), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    double *trim_us = mmap(NULL, n * sizeof(double), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    double *free_us = mmap(NULL, n * sizeof(double), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    size_t blocks_n = 0, states_n = 0, trims_n = 0, frees_n = 0;
    if (threshold) mallopt(M_MMAP_THRESHOLD, (int)threshold);
    if (warm) {
        char *p = malloc((size_t)warm);
        memset(p, 1, (size_t)warm);
        // Keeps the compiler from leaving the pair out.
        __asm__ volatile("" : : "r"(p) : "memory");
        free(p);
    }
    pthread_t th[THREADS];
    for (int i = 0; i < THREADS; i++) {
        sem_init(&workers[i].go, 0, 0);
        sem_init(&workers[i].done, 0, 0);
        pthread_create(&th[i], NULL, work, &workers[i]);
    }
    // Each thread takes its arena now, as the threads of the server do before the store fills.
    for (int i = 0; i < THREADS; i++) {
        event_t e = {{ALLOC | (uint64_t)i << 8, 0x10 + (uint64_t)i * 16, 0, 64}};
        workers[i].e = &e;
        workers[i].trim = 0;
        sem_post(&workers[i].go);
        sem_wait(&workers[i].done);
    }
    size_t start = rss_anon();
    printf("START rss_mib=%.0f events=%zu trim=%d threshold=%ld warm=%ld glibc=%s\n", MIB(start), n, trim,
           threshold, warm, gnu_get_libc_version());
    double *outside = mmap(NULL, n * sizeof(double), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    size_t rows = 0;
    double peak = -1e18;
    uint64_t last_store = 0;
    int full = 0;
    for (size_t i = 0; i < n; i++) {
        const event_t *e = &events[i];
        uint64_t op = e->w[0] & 0xff, tag = (e->w[0] >> 8) & 0xff;
        if (op == MARK) {
            size_t rss = rss_anon();
            struct mallinfo2 m = mallinfo2();
            double above = MIB(rss) - MIB(start), store = MIB(e->w[2]);
            if (e->w[2] < last_store) full = 1;
            last_store = e->w[2];
            outside[rows++] = above - store;
            if (above - store > peak) peak = above - store;
            printf("ROW %lu store_mib=%.0f blocks=%lu snapshots=%lu above_mib=%.0f outside_mib=%.0f hblkhd_mib=%.0f "
                   "fordblks_mib=%.0f\n", (unsigned long)e->w[1], store, (unsigned long)(e->w[3] >> 32),
                   (unsigned long)(e->w[3] & 0xffffffff), above, above - store, MIB(m.hblkhd), MIB(m.fordblks));
            continue;
        }
        if (tag >= THREADS) tag = 0;
        worker_t *w = &workers[tag];
        int last_free = tag == BIN && op == FREE &&
                        (i + 1 == n || ((events[i + 1].w[0] >> 8) & 0xff) != BIN);
        w->e = e;
        w->trim = trim && last_free;
        sem_post(&w->go);
        sem_wait(&w->done);
        // The copies once the store has dropped something: then they may reuse what it freed.
        if (tag == COPIER && op == ALLOC && e->w[3] == 1 << 20 && full) block_us[blocks_n++] = w->took * 1e6;
        if (tag == COPIER && op == REALLOC && e->w[3] > 32 << 20) state_us[states_n++] = w->took * 1e6;
        if (tag == BIN && op == FREE && e->w[3] == 1 << 20) free_us[frees_n++] = w->took * 1e6;
        if (w->trim_took >= 0) trim_us[trims_n++] = w->trim_took * 1e6;
    }
    size_t third = rows - rows / 3;
    printf("END rows=%zu outside_peak_mib=%.0f outside_end_mib=%.0f growth_last_third_mib=%.0f conflicts=%ld\n",
           rows, peak, rows ? outside[rows - 1] : 0, rows ? outside[rows - 1] - outside[third > 0 ? third - 1 : 0] : 0,
           conflicts);
    times("array_1mib_when_full", block_us, blocks_n);
    times("snapshot_realloc", state_us, states_n);
    times("malloc_trim", trim_us, trims_n);
    times("bin_free_1mib", free_us, frees_n);
    return 0;
}
