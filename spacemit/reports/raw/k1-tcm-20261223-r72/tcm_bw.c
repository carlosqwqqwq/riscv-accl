#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>
#include <riscv_vector.h>
#include "spine_tcm.h"

#define BLK (131072)
#define COLD (64 * 1024 * 1024)

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}
static inline uint64_t rdcycle(void) { uint64_t c; __asm__ volatile("csrr %0, cycle" : "=r"(c)); return c; }
static void pin(int c) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

static void vec_fill(float * p, int n) {
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        __riscv_vse32_v_f32m4(p + i, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
        i += (int)vl;
    }
}
static float vec_sum(const float * p, int n) {
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        vfloat32m4_t v = __riscv_vle32_v_f32m4(p + i, vl);
        acc = __riscv_vfadd_vv_f32m4(acc, v, vl);
        i += (int)vl;
    }
    size_t vl1 = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t s = __riscv_vfredusum_vs_f32m4_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, vl1), vl1);
    return __riscv_vfmv_f_s_f32m1_f32(s);
}
static void vec_copy(float * dst, const float * src, int n) {
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        __riscv_vse32_v_f32m4(dst + i, __riscv_vle32_v_f32m4(src + i, vl), vl);
        i += (int)vl;
    }
}

struct th_arg { int core; void * blk; const uint8_t * cold; int iters; double ns; };

static void * cold_copy_thread(void * a_) {
    struct th_arg * a = a_;
    pin(a->core);
    const uint8_t * src = a->cold;
    double t0 = now_ns();
    for (int i = 0; i < a->iters; i++) memcpy(a->blk, src + (size_t)(i % 128) * BLK, BLK);
    a->ns = now_ns() - t0;
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("start\n");
    spine_tcm_mem_info_t info;
    spine_tcm_mem_info(&info);
    void * blocks[4];
    for (int i = 0; i < 4; i++) { blocks[i] = spine_tcm_mem_get(i); if (!blocks[i]) { printf("get %d failed\n", i); return 1; } }
    pin(0);
    float * hot = NULL; posix_memalign((void**)&hot, 64, BLK);
    float * hot_tcm = blocks[0];
    int n = BLK / 4;
    vec_fill(hot, n);

    printf("acquired blocks\n");
    // 1. vector read/write throughput (hot DDR vs TCM)
    const int REPS = 200;
    double t0 = now_ns(); volatile float sink = 0;
    for (int r = 0; r < REPS; r++) sink += vec_sum(hot, n);
    double t_ddr_sum = (now_ns() - t0) / REPS;
    t0 = now_ns();
    for (int r = 0; r < REPS; r++) sink += vec_sum(hot_tcm, n);
    double t_tcm_sum = (now_ns() - t0) / REPS;
    t0 = now_ns();
    for (int r = 0; r < REPS; r++) vec_fill(hot, n);
    double t_ddr_fill = (now_ns() - t0) / REPS;
    t0 = now_ns();
    for (int r = 0; r < REPS; r++) vec_fill(hot_tcm, n);
    double t_tcm_fill = (now_ns() - t0) / REPS;
    t0 = now_ns();
    for (int r = 0; r < REPS; r++) vec_copy(hot_tcm, hot, n);
    double t_to_tcm = (now_ns() - t0) / REPS;
    t0 = now_ns();
    for (int r = 0; r < REPS; r++) vec_copy(hot, hot_tcm, n);
    double t_from_tcm = (now_ns() - t0) / REPS;
    printf("vec_sum  ddr=%7.0f ns (%5.1f GB/s) tcm=%7.0f ns (%5.1f GB/s) [sink %.0f]\n",
           t_ddr_sum, BLK / t_ddr_sum, t_tcm_sum, BLK / t_tcm_sum, (double)sink);
    printf("vec_fill ddr=%7.0f ns (%5.1f GB/s) tcm=%7.0f ns (%5.1f GB/s)\n",
           t_ddr_fill, BLK / t_ddr_fill, t_tcm_fill, BLK / t_tcm_fill);
    printf("vec_copy hot->tcm=%7.0f ns (%5.1f GB/s) tcm->hot=%7.0f ns (%5.1f GB/s)\n",
           t_to_tcm, BLK / t_to_tcm, t_from_tcm, BLK / t_from_tcm);

    printf("bw done\n");
    // 3. cold DDR streaming into TCM: 1/2/4 cores concurrent
    uint8_t * cold = NULL; posix_memalign((void**)&cold, 64, COLD);
    memset(cold, 1, COLD);
    for (int nt = 1; nt <= 4; nt *= 2) {
        pthread_t th[4]; struct th_arg args[4];
        double t0 = now_ns();
        for (int i = 0; i < nt; i++) {
            args[i] = (struct th_arg){ i, blocks[i], cold + (size_t)i * (COLD / 4), 128 };
            pthread_create(&th[i], NULL, cold_copy_thread, &args[i]);
        }
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
        double wall = now_ns() - t0;
        double total_bytes = (double)nt * 128 * BLK;
        printf("cold stream %d core(s): wall=%.0f ns total=%.1f GB/s\n", nt, wall, total_bytes / wall);
    }
    return 0;
}

