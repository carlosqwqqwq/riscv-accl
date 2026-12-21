// Compare one query with a direct sum in double precision.
#include "shape.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static std::vector<float> reference(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v) {
    const int heads = q->ne[2];
    std::vector<float> result(heads * dim);
    auto unpack = ggml_get_type_traits(k->type)->to_float;
    for (int h = 0; h < heads; ++h) {
        const float * x = static_cast<const float *>(q->data) + h * dim;
        double total = 0, y[dim] = {};
        for (int t = 0; t < k->ne[1]; ++t) {
            const size_t offset = t * k->nb[1] + (h / group_size) * k->nb[2];
            float key[dim], value[dim];
            unpack(static_cast<const char *>(k->data) + offset, key, dim);
            unpack(static_cast<const char *>(v->data) + offset, value, dim);
            double dot = 0;
            for (int j = 0; j < dim; ++j) dot += double(x[j]) * key[j];
            double weight = std::exp(dot / std::sqrt(double(dim)));
            total += weight;
            for (int j = 0; j < dim; ++j) y[j] += weight * value[j];
        }
        for (int j = 0; j < dim; ++j) result[h * dim + j] = float(y[j] / total);
    }
    return result;
}

int main(int argc, char ** argv) {
    constexpr int d = dim, repeats = 3;
    constexpr float tolerance = 2e-3f;
    const char * arms[] = {"f16", "q8_0", "q8_0", "f16"};
    auto [heads, n, type] = read_shape(argc, argv, arms, 1, repeats, tolerance);
    const int kv = heads / group_size;
    const auto format = type == "f16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    ggml_cpu_init();
    auto * ctx = ggml_init({16 * 1024 * 1024 + 2 * ggml_row_size(format, d) * n * kv, nullptr, false});
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, heads, 1);
    auto * k = ggml_new_tensor_4d(ctx, format, d, n, kv, 1);
    auto * v = ggml_new_tensor_4d(ctx, format, d, n, kv, 1);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, 1, 1, 1);
    std::fill_n(static_cast<ggml_fp16_t *>(mask->data), n, 0);
    uint32_t seed = 42;
    auto draw = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 16) - 32768) / 32768.f;
    };
    std::generate_n(static_cast<float *>(q->data), ggml_nelements(q), draw);
    std::vector<float> input(ggml_nelements(k));
    for (auto * tensor : {k, v}) {
        std::generate(input.begin(), input.end(), draw);
        if (format == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(input.data(), static_cast<ggml_fp16_t *>(tensor->data), input.size());
        } else {
            ggml_get_type_traits(format)->from_float_ref(input.data(), tensor->data, input.size());
        }
        tensor->nb[2] = ggml_row_size(format, d);
        tensor->nb[1] = tensor->nb[2] * kv;
    }
    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f / std::sqrt(float(d)), 0, 0);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    auto plan = ggml_graph_plan(graph, workers, nullptr);
    std::vector<unsigned char> work(plan.work_size);
    plan.work_data = work.data();
    auto * out = static_cast<float *>(dst->data);
    auto compute = [&]() {
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    };
    const auto expected = reference(q, k, v);
    setenv("SPINE_K1_FA_Q8_KV", "1", 1);
    setenv("SPINE_K1_TRACE", "1", 1);
    compute();
    unsetenv("SPINE_K1_TRACE");
    float error = 0;
    double elapsed = 0;
    for (int pass = 0; pass < repeats; ++pass) {
        std::fill_n(out, expected.size(), NAN);
        auto start = std::chrono::steady_clock::now();
        compute();
        elapsed += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        for (size_t i = 0; i < expected.size(); ++i) {
            float diff = std::fabs(out[i] - expected[i]);
            if (!(diff <= tolerance)) {
                std::fprintf(stderr, "Mismatch at %zu: %.9g vs %.9g\n", i, out[i], expected[i]);
                return 1;
            }
            error = std::max(error, diff);
        }
    }
    std::printf("%s %d %d %zu %.9g %.6f\n", type.c_str(), heads, n, repeats * expected.size(), error, elapsed / repeats);
    ggml_free(ctx);
}
