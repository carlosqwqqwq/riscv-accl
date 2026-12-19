// QEMU has no K1 matrix instructions. Read the IME layout with scalar operations.
#include "ime_env.h"
#include "ime_kernels.h"
#include "spacemit_spert_adapter.h"
#include "traits.h"
#include <cmath>
#include <cstdlib>
#include <pthread.h>
#include <thread>

namespace ggml::cpu::riscv64_spacemit {
static spine_barrier_t pairs[spine_init_barrier_count];

spine_env_info::spine_env_info() {
    use_ime1 = true;
    init_barrier = pairs;
    spine_barrier_init(pairs, spine_init_barrier_count, 2);
}
spine_env_info::~spine_env_info() = default;
spine_env_info global_spine_env_info;

void * spine_mem_pool_alloc(size_t size, size_t alignment) noexcept {
    void * p;
    return posix_memalign(&p, alignment, size) ? nullptr : p;
}

void spine_mem_pool_free(void * p) noexcept {
    std::free(p);
}
}

static ggml::cpu::tensor_traits * traits(const ggml_tensor * op) {
    return static_cast<ggml::cpu::tensor_traits *>(op->src[0]->extra);
}

bool ggml_cpu_extra_compute_forward(ggml_compute_params * params, ggml_tensor * op) {
    return traits(op)->compute_forward(params, op);
}

bool ggml_cpu_extra_work_size(int nth, const ggml_tensor * op, size_t * size) {
    return traits(op)->work_size(nth, op, *size);
}

static thread_local int group;
static pthread_barrier_t barriers[2];

int spacemit_spert_native_pool_enabled() {
    return 1;
}

void spacemit_spert_set_active_group(int subset) {
    group = subset;
}

void spacemit_spert_grid_sync() {
    pthread_barrier_wait(&barriers[group]);
}

void * spacemit_spert_shared_buffer(long * size) {
    alignas(64) static thread_local unsigned char buffer[128 * 1024];
    *size = sizeof(buffer);
    return buffer;
}

int spacemit_spert_launch_graph_kernel(void (*fn)(int, int, void *), void * data, int nth) {
    for (int i = 0; i < 2; ++i) {
        GGML_ASSERT(pthread_barrier_init(&barriers[i], nullptr, nth / (i + 1)) == 0);
    }
    std::vector<std::thread> workers;
    for (int i = 0; i < nth; ++i) {
        workers.emplace_back(fn, i, nth, data);
    }
    for (auto & worker : workers) {
        worker.join();
    }
    for (auto & barrier : barriers) {
        GGML_ASSERT(pthread_barrier_destroy(&barrier) == 0);
    }
    return 0;
}

namespace spacemit_kernels::ime1 {
size_t gemm_kernel_i8i4(size_t block, const uint8_t * a, const uint8_t * w, const uint8_t *,
                        float * out, size_t m, size_t n, size_t blocks, size_t ldc) {
    constexpr size_t cols = 16, group_size = 8;
    const size_t rows = m >= 4 ? 4 : 1;
    const size_t scales = cols * sizeof(_Float16);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < n; ++c) {
            float y = 0;
            for (size_t b = 0; b < blocks; ++b) {
                const auto * tile = w + (c / cols * blocks + b) * (cols * block / 2 + scales);
                const auto * act = a + b * (block + sizeof(float)) * rows;
                float sa = reinterpret_cast<const float *>(act)[r];
                float sw = reinterpret_cast<const _Float16 *>(tile)[c % cols];
                int dot = 0;
                for (size_t j = 0; j < block; ++j) {
                    // IME interleaves groups of eight values from each activation row.
                    const size_t g = j / group_size, lane = j % group_size;
                    int v = int8_t(act[rows * sizeof(float) + (g * rows + r) * group_size + lane]);
                    int q = tile[scales + (g / 2 * cols + c % cols) * group_size + lane];
                    dot += v * (((q >> (4 * (g % 2))) & 15) - 8);
                }
                y = std::fma(sa * sw, float(dot), y);
            }
            out[r * ldc + c] = y;
        }
    }
    return rows;
}

size_t gemm_kernel_i8i8(size_t, const uint8_t *, const uint8_t *, const uint8_t *,
                        float *, size_t, size_t, size_t, size_t) {
    GGML_ABORT("Unexpected Q8 weight");
}
}
