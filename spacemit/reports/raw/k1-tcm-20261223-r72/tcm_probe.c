#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>
#include <signal.h>
#include <sys/wait.h>
#include <pthread.h>
#include "spine_tcm.h"

#define BLK (131072)
#define ITERS 200

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void pin(int c) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    sched_yield();
}

struct res { int ok; double ns_copy_in, ns_copy_out, ns_sum_tcm, ns_sum_ddr; double checksum; };

static int run_child(int core, int blk, int fd) {
    struct res r; memset(&r, 0, sizeof(r));
    pin(core);
    void * tcm = spine_tcm_mem_get(blk);
    if (!tcm) { write(fd, &r, sizeof(r)); _exit(2); }
    uint8_t * ddr = NULL;
    posix_memalign((void**)&ddr, 64, BLK);
    memset(ddr, 0x5a, BLK);
    memset(tcm, 0x00, BLK);
    r.ok = 1;
    double t0 = now_ns();
    for (int i = 0; i < ITERS; i++) memcpy(tcm, ddr, BLK);
    double t1 = now_ns();
    r.ns_copy_in = (t1 - t0) / ITERS;
    { uint8_t *p = (uint8_t*)tcm; volatile uint64_t s=0; for (int i=0;i<BLK;i++) s += p[i]; r.checksum = (double)s; }
    t0 = now_ns();
    for (int i = 0; i < ITERS; i++) memcpy(ddr, tcm, BLK);
    t1 = now_ns();
    r.ns_copy_out = (t1 - t0) / ITERS;
    volatile uint64_t acc = 0;
    uint64_t * a = (uint64_t*)tcm;
    t0 = now_ns();
    for (int rep = 0; rep < ITERS; rep++) { uint64_t s = 0; for (int i = 0; i < BLK/8; i++) s += a[i]; acc += s; }
    t1 = now_ns();
    r.ns_sum_tcm = (t1 - t0) / ITERS;
    uint64_t * b = (uint64_t*)ddr;
    t0 = now_ns();
    for (int rep = 0; rep < ITERS; rep++) { uint64_t s = 0; for (int i = 0; i < BLK/8; i++) s += b[i]; acc += s; }
    t1 = now_ns();
    r.ns_sum_ddr = (t1 - t0) / ITERS;
    r.checksum += (double)acc;
    free(ddr);
    write(fd, &r, sizeof(r));
    return 0;
}

int main(int argc, char ** argv) {
    printf("version=%s available=%d\n", spine_tcm_version(), spine_tcm_is_available());
    spine_tcm_mem_info_t info;
    if (spine_tcm_mem_info(&info) == 0)
        printf("layout: blk_size=%zu blk_num=%zu is_fake=%d\n", info.blk_size, info.blk_num, info.is_fake_tcm);
    for (int id = 0; id < 4; id++) {
        spine_tcm_block_info_t bi; memset(&bi, 0, sizeof(bi));
        int rc = spine_tcm_block_info(id, &bi);
        printf("block[%d] before get: rc=%d va=%p size=%zu phys=0x%llx aff=0x%llx owner_tid=%d acquired=%d\n",
               id, rc, bi.va, bi.size, (unsigned long long)bi.phys_addr, (unsigned long long)bi.cpu_affinity_mask, bi.owner_tid, bi.is_acquired);
    }
    for (int id = 0; id < 4; id++) {
        void * p = spine_tcm_mem_get(id);
        spine_tcm_block_info_t bi; memset(&bi, 0, sizeof(bi));
        spine_tcm_block_info(id, &bi);
        printf("block[%d] after get: ptr=%p size=%zu phys=0x%llx aff=0x%llx owner_tid=%d acquired=%d\n",
               id, p, bi.size, (unsigned long long)bi.phys_addr, (unsigned long long)bi.cpu_affinity_mask, bi.owner_tid, bi.is_acquired);
    }
    { FILE * f = fopen("/proc/self/maps", "r"); char line[512];
      if (f) { while (fgets(line, sizeof(line), f)) if (strstr(line, "/dev/tcm")) printf("MAP %s", line); fclose(f); } }
    if (argc >= 2 && strcmp(argv[1], "info") == 0) return 0;
    int blocks[] = {0, 1, 2, 3};
    for (int b = 0; b < 4; b++) {
        for (int c = 0; c < 8; c++) {
            int fds[2]; if (pipe(fds) != 0) continue;
            pid_t pid = fork();
            if (pid == 0) { close(fds[0]); run_child(c, blocks[b], fds[1]); close(fds[1]); _exit(0); }
            close(fds[1]);
            struct res r; memset(&r, 0, sizeof(r));
            ssize_t n = read(fds[0], &r, sizeof(r)); close(fds[0]);
            int st = 0; waitpid(pid, &st, 0);
            if (n == sizeof(r) && r.ok) {
                printf("blk%d core%d copy_in=%7.0f ns (%5.1f GB/s) copy_out=%7.0f ns (%5.1f GB/s) sum_tcm=%7.0f sum_ddr=%7.0f checksum=%.0f\n",
                       blocks[b], c, r.ns_copy_in, BLK / r.ns_copy_in, r.ns_copy_out, BLK / r.ns_copy_out, r.ns_sum_tcm, r.ns_sum_ddr, r.checksum);
            } else {
                printf("blk%d core%d FAILED status=%d sig=%d n=%zd\n", blocks[b], c, WIFEXITED(st)?WEXITSTATUS(st):-1, WIFSIGNALED(st)?WTERMSIG(st):0, n);
            }
            fflush(stdout);
        }
    }
    return 0;
}

