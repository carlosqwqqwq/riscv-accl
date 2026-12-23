#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>
#include <riscv_vector.h>

#define SEG (16 * 1024 * 1024)

static double now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1e9 + ts.tv_nsec; }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s); }
struct arg { int core; const float * buf; int floats; double ns; float out; };
static void * run(void * p) {
    struct arg * a = p; pin(a->core);
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    double t0 = now_ns();
    const float * x = a->buf; int n = a->floats;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        acc = __riscv_vfadd_vv_f32m4(acc, __riscv_vle32_v_f32m4(x + i, vl), vl);
        i += (int) vl;
    }
    double t1 = now_ns();
    size_t vl1 = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t s = __riscv_vfredusum_vs_f32m4_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, vl1), vl1);
    a->out = __riscv_vfmv_f_s_f32m1_f32(s);
    a->ns = t1 - t0;
    return NULL;
}
static void test(int nthreads, const int * cores) {
    float * buf = NULL; posix_memalign((void**)&buf, 64, (size_t)nthreads * SEG);
    size_t nf = (size_t)nthreads * SEG / 4;
    for (size_t i = 0; i < nf; i++) buf[i] = 1.0f;
    pthread_t th[8]; struct arg args[8];
    for (int i = 0; i < nthreads; i++) {
        args[i] = (struct arg){ cores[i], buf + (size_t)i * (SEG / 4), SEG / 4, 0, 0 };
        pthread_create(&th[i], NULL, run, &args[i]);
    }
    double t0 = now_ns();
    for (int i = 0; i < nthreads; i++) pthread_join(th[i], NULL);
    double wall = now_ns() - t0;
    double total = (double)nthreads * SEG;
    printf("threads=%d cores:", nthreads);
    for (int i = 0; i < nthreads; i++) printf(" %d", cores[i]);
    printf(" wall=%.0f ns total=%.1f GB/s\n", wall, total / wall);
    free(buf);
}
int main(void) {
    int c1[] = {0};
    int c2[] = {0, 1};
    int c4a[] = {0, 1, 2, 3};
    int c4b[] = {4, 5, 6, 7};
    int c8[] = {0, 1, 2, 3, 4, 5, 6, 7};
    test(1, c1);
    test(2, c2);
    test(4, c4a);
    test(4, c4b);
    test(8, c8);
    return 0;
}

