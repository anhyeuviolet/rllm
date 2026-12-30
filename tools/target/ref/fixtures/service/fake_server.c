/* rllm-server as far as test_service_docker.py needs it: it opens the three libraries of the image as
 * the real one does, answers /health, /metrics and the questions of service_drill.py, streams, and
 * drains on TERM. --fake-exit N ends with N before it is ready. No card is touched. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef COMMIT
#define COMMIT "unknown"
#endif

static atomic_int running, over;
static int listener;

static const char *value(int argc, char **argv, const char *flag) {
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], flag)) return argv[i + 1];
    return NULL;
}

static int put(int fd, const char *text) { return send(fd, text, strlen(text), MSG_NOSIGNAL) < 0; }

static void reply(int fd, const char *status, const char *body) {
    char head[256];
    snprintf(head, sizeof head, "HTTP/1.1 %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", status, strlen(body));
    if (!put(fd, head)) put(fd, body);
}

static void *serve(void *arg) {
    int fd = (int)(long)arg;
    char in[8192] = "", key[300], text[200];
    size_t have = 0;
    ssize_t n;
    char *body;
    /* The head, then as much of the body as it says. */
    while (have + 1 < sizeof in && (n = recv(fd, in + have, sizeof in - 1 - have, 0)) > 0) {
        in[have += (size_t)n] = 0;
        if (!(body = strstr(in, "\r\n\r\n"))) continue;
        const char *length = strcasestr(in, "content-length:");
        if (have >= (size_t)(body + 4 - in) + (length ? (size_t)atol(length + 15) : 0)) break;
    }
    snprintf(key, sizeof key, "Bearer %s", getenv("NINFER_KEY") ? getenv("NINFER_KEY") : "");
    if (strstr(in, "GET /health")) {
        reply(fd, "200 OK", "{\"front\":\"live\"}");
    } else if (strstr(in, "GET /metrics")) {
        snprintf(text, sizeof text, "vllm:num_requests_running{m=\"x\"} %d\n", atomic_load(&running));
        reply(fd, "200 OK", text);
    } else if (!strstr(in, key)) {
        reply(fd, "401 Unauthorized", "");
    } else if (strstr(in, "\"stream\"")) {
        atomic_fetch_add(&running, 1);
        put(fd, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
        while (!atomic_load(&over) && !put(fd, "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n")) usleep(10000);
        put(fd, "data: [DONE]\n\n");
        atomic_fetch_sub(&running, 1);
    } else {
        const char *said = strstr(in, "17 times") ? "391" : strstr(in, "planet'") ? "PLANET" : "Tokyo";
        snprintf(text, sizeof text, "{\"choices\":[{\"message\":{\"content\":\"%s\"}}]}", said);
        reply(fd, "200 OK", text);
    }
    close(fd);
    return NULL;
}

static void open_library(const char *name) {
    if (!dlopen(name, RTLD_NOW)) {
        fprintf(stderr, "rllm-server: %s\n", dlerror());
        exit(1);
    }
}

static void *stop(void *arg) {
    sigset_t *set = arg;
    int sig;
    sigwait(set, &sig);
    shutdown(listener, SHUT_RDWR);
    close(listener);
    sleep(3); /* the drain */
    atomic_store(&over, 1);
    usleep(300000);
    fprintf(stderr, "the model gave its memory back\n");
    exit(0);
}

int main(int argc, char **argv) {
    const char *hash = getenv("RLLM_BINARY_SHA256"), *listen_on = value(argc, argv, "--listen"), *end = value(argc, argv, "--fake-exit");
    fprintf(stderr, "rllm-server fake commit=%s binary_sha256=%s\n", COMMIT, hash ? hash : "unknown");
    if (end) return atoi(end);
    if (!listen_on || !strrchr(listen_on, ':')) return 10;
    dlopen("libnvrtc.so", RTLD_NOW); /* as cudarc: a name that is not there comes first */
    open_library("libnvrtc.so.13");
    open_library("libcublasLt.so.13");
    FILE *cache = fopen("/cache/kernel", "a");
    if (!cache) return 1;
    fclose(cache);

    static sigset_t set;
    pthread_t thread;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &set, NULL);
    pthread_create(&thread, NULL, stop, &set);
    struct sockaddr_in at = {.sin_family = AF_INET, .sin_port = htons((unsigned short)atoi(strrchr(listen_on, ':') + 1))};
    int one = 1;
    listener = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(listener, (struct sockaddr *)&at, sizeof at) || listen(listener, 64)) return 15;
    fprintf(stderr, "ready on %s\n", listen_on);
    for (;;) {
        int fd = accept(listener, NULL, NULL);
        if (fd < 0) pause();
        pthread_create(&thread, NULL, serve, (void *)(long)fd);
        pthread_detach(thread);
    }
}
