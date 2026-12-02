#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_FILES 256
#define CHUNK (2 * 1024 * 1024)

static char g_dir[1024];
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_names[MAX_FILES][256];
static int g_fds[MAX_FILES];
static uint64_t g_sizes[MAX_FILES];
static int g_nfiles = 0;

static int recv_all(int s, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(s, p + got, n - got, 0);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int send_all(int s, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = send(s, p + sent, n - sent, 0);
        if (r <= 0) return -1;
        sent += (size_t)r;
    }
    return 0;
}

static uint32_t open_cached(const char *name, uint64_t *out_size) {
    if (!name[0] || strchr(name, '/') || strstr(name, "..")) return 0xFFFFFFFFu;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_nfiles; i++) {
        if (strcmp(g_names[i], name) == 0) {
            *out_size = g_sizes[i];
            pthread_mutex_unlock(&g_mu);
            return (uint32_t)i;
        }
    }
    if (g_nfiles >= MAX_FILES) { pthread_mutex_unlock(&g_mu); return 0xFFFFFFFFu; }
    char path[1400];
    snprintf(path, sizeof(path), "%s/%s", g_dir, name);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { pthread_mutex_unlock(&g_mu); return 0xFFFFFFFFu; }
    fcntl(fd, F_NOCACHE, 1);
    struct stat st;
    if (fstat(fd, &st) < 0) { close(fd); pthread_mutex_unlock(&g_mu); return 0xFFFFFFFFu; }
    int id = g_nfiles++;
    strncpy(g_names[id], name, 255);
    g_names[id][255] = 0;
    g_fds[id] = fd;
    g_sizes[id] = (uint64_t)st.st_size;
    *out_size = g_sizes[id];
    pthread_mutex_unlock(&g_mu);
    return (uint32_t)id;
}

static void *client_thread(void *arg) {
    int s = (int)(intptr_t)arg;
    int one = 1, sz = 4 * 1024 * 1024;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    uint8_t *buf = (uint8_t *)malloc(CHUNK);
    if (!buf) { close(s); return NULL; }
    for (;;) {
        uint8_t op;
        if (recv_all(s, &op, 1) < 0) break;
        if (op == 1) { // OPEN
            uint16_t nlen;
            if (recv_all(s, &nlen, 2) < 0 || nlen >= 256) break;
            char name[256];
            if (recv_all(s, name, nlen) < 0) break;
            name[nlen] = 0;
            uint64_t fsz = 0;
            uint32_t id = open_cached(name, &fsz);
            uint8_t rep[12];
            memcpy(rep, &id, 4);
            memcpy(rep + 4, &fsz, 8);
            if (send_all(s, rep, 12) < 0) break;
        } else if (op == 2) { // READ
            uint8_t req[20];
            if (recv_all(s, req, 20) < 0) break;
            uint32_t id; uint64_t off, len;
            memcpy(&id, req, 4); memcpy(&off, req + 4, 8); memcpy(&len, req + 12, 8);
            if (id >= (uint32_t)g_nfiles) break;
            int fd = g_fds[id];
            uint64_t done = 0;
            int ok = 1;
            while (done < len) {
                size_t want = (len - done > CHUNK) ? CHUNK : (size_t)(len - done);
                size_t mis = (size_t)((off + done) & 16383);
                if (mis && want > 16384 - mis) want = 16384 - mis;
                ssize_t r = pread(fd, buf, want, (off_t)(off + done));
                if (r <= 0) { ok = 0; break; }
                if (send_all(s, buf, (size_t)r) < 0) { ok = 0; break; }
                done += (uint64_t)r;
            }
            if (!ok) break;
        } else {
            break;
        }
    }
    free(buf);
    close(s);
    return NULL;
}

typedef struct { const char *ip; int port; } BindArg;

static void *listen_thread(void *arg) {
    BindArg *ba = (BindArg *)arg;
    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)ba->port);
    inet_pton(AF_INET, ba->ip, &addr.sin_addr);
    if (bind(ls, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(ls, 64) < 0) {
        fprintf(stderr, "shard_srv: bind/listen %s:%d failed: %s\n", ba->ip, ba->port, strerror(errno));
        return NULL;
    }
    fprintf(stderr, "shard_srv: listening on %s:%d\n", ba->ip, ba->port);
    for (;;) {
        int cs = accept(ls, NULL, NULL);
        if (cs < 0) continue;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_create(&th, &attr, client_thread, (void *)(intptr_t)cs);
        pthread_attr_destroy(&attr);
    }
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: shard_srv MODEL_DIR PORT IP1 [IP2...]\n"); return 2; }
    strncpy(g_dir, argv[1], sizeof(g_dir) - 1);
    int port = atoi(argv[2]);
    int n = argc - 3;
    pthread_t th[16];
    BindArg ba[16];
    for (int i = 0; i < n && i < 16; i++) {
        ba[i].ip = argv[3 + i];
        ba[i].port = port;
        pthread_create(&th[i], NULL, listen_thread, &ba[i]);
    }
    for (int i = 0; i < n && i < 16; i++) pthread_join(th[i], NULL);
    return 0;
}
