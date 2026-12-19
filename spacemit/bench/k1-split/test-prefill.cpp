#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "traits.h"
#include "spacemit/ime.h"
#include "spacemit/spacemit_spert_adapter.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
struct Job {
    ggml_tensor * op;
    std::vector<uint8_t> scratch;
};

void run(int id, int nth, void * data) {
    Job & job = *static_cast<Job *>(data);
    ggml_compute_params args{id, nth, job.scratch.size(), job.scratch.data(), nullptr, false};
    if (!spine_k1_split_ffn(&args, job.op, nth / 2)) {
        std::fprintf(stderr, "Split dispatch failed.\n");
        std::_Exit(1);
    }
    spacemit_spert_grid_sync();
}
}

int main() {
    ggml_cpu_init();
    constexpr int k = 256, n = 2048, threads = 8, blocks = k / QK4_0;
    auto * weights = ggml_init({1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_0, k, n);
    ggml_set_name(w, "blk.0.attn_output.weight");
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(weights, ggml_backend_cpu_riscv64_spacemit_buffer_type());
    if (!buf) {
        std::fprintf(stderr, "Cannot allocate weights.\n");
        return 1;
    }
    uint32_t seed = 42;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 16;
    };
    std::vector<block_q4_0> raw(n * blocks);
    for (auto & item : raw) {
        item.d = ggml_fp32_to_fp16(float(1 + next() % 4) / 128.f);
        for (auto & q : item.qs) {
            q = uint8_t(next());
        }
    }
    ggml_backend_tensor_set(w, raw.data(), 0, ggml_nbytes(w));
    int checked = 0;
    for (int rows : {1, 2, 3, 4, 5, 7, 9, 15, 16, 17, 31, 32, 49}) {
        auto * ctx = ggml_init({1024*1024, nullptr, false});
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        auto * a = static_cast<float *>(x->data);
        // Each block has an exact scale and a maximum of 127 after quantization.
        for (int i = 0; i < rows * k; ++i) {
            a[i] = (i % QK4_0 == 0 ? 127 : int(next() % 255) - 127) / 128.f;
        }
        Job job{ggml_mul_mat(ctx, w, x), {}};
        auto * out = static_cast<float *>(job.op->data);
        std::fill_n(out, rows * n, NAN);
        size_t size;
        if (!ggml_cpu_extra_work_size(threads, job.op, &size)) {
            std::fprintf(stderr, "Cannot get workspace size.\n");
            return 1;
        }
        job.scratch.resize(size);
        if (spacemit_spert_launch_graph_kernel(run, &job, threads)) {
            std::fprintf(stderr, "Cannot start worker threads.\n");
            return 1;
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < n; ++c) {
                float expected = 0;
                for (int b = 0; b < blocks; ++b) {
                    const auto & item = raw[c * blocks + b];
                    const auto * p = a + r * k + b * QK4_0;
                    float dot = 0;
                    for (int j = 0; j < QK4_0 / 2; ++j) {
                        dot += p[j] * ((item.qs[j] & 15) - 8) + p[j + QK4_0 / 2] * ((item.qs[j] >> 4) - 8);
                    }
                    expected += ggml_fp16_to_fp32(item.d) * dot;
                }
                if (out[r*n+c] != expected) {
                    std::fprintf(stderr, "rows=%d row=%d col=%d actual=%.9g expected=%.9g\n",
                                 rows, r, c, out[r*n+c], expected);
                    return 1;
                }
                ++checked;
            }
        }
        ggml_free(ctx);
    }
    std::printf("K=%d N=%d checked=%d errors=0\n", k, n, checked);
    ggml_backend_buffer_free(buf);
    ggml_free(weights);
}
