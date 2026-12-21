// Check the wide GQA attention kernel with history parts against a double sum.
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

// Use a POSIX barrier for the test threads.
static pthread_barrier_t barrier;
extern "C" void ggml_barrier(struct ggml_threadpool * tp) {
    (void) tp;
    pthread_barrier_wait(&barrier);
}

#include "rvv_kernels.cpp"

using namespace spacemit_kernels::rvv;

// Both model shapes use four query heads for each key head.
constexpr int workers = 8, group_size = 4, dim = 256;
constexpr int period = 131;
constexpr int tile = ggml_fa_tile_config::KV;

struct Case {
    int heads, rows, history;
    const char * mask, * sink, * type;
};

// Cover full and partial stripes, finite bias, and empty rows.
static const Case cases[] = {
    {8, 32, 32768, "causal", "0", "f16"}, {16, 32, 32768, "causal", "0", "f16"},
    {8, 32, 256, "causal", "0", "f16"},   {8, 32, 511, "causal", "0", "f16"},
    {8, 32, 512, "causal", "0", "f16"},   {8, 32, 513, "causal", "0", "f16"},
    {8, 32, 1000, "causal", "0", "f16"},  {8, 7, 1000, "causal", "0", "f16"},
    {8, 2, 1000, "causal", "0", "f16"},   {16, 32, 255, "causal", "0", "f16"},
    {16, 32, 256, "causal", "0", "f16"},  {16, 32, 257, "causal", "0", "f16"},
    {16, 32, 1000, "causal", "0", "f16"}, {16, 7, 1000, "causal", "0", "f16"},
    {16, 2, 1000, "causal", "0", "f16"},  {8, 32, 1000, "tiles", "0", "f16"},
    {8, 32, 1000, "part", "0", "f16"},    {8, 32, 1000, "rows", "0", "f16"},
    {16, 32, 1000, "tiles", "0", "f16"},  {16, 32, 1000, "part", "0", "f16"},
    {16, 32, 1000, "rows", "0", "f16"},   {8, 32, 1000, "causal", "1", "f16"},
    {8, 32, 1000, "rows", "1", "f16"},    {16, 32, 1000, "causal", "1", "f16"},
    {16, 32, 1000, "rows", "1", "f16"},   {8, 32, 1000, "causal", "0", "q8_0"},
    {8, 32, 1000, "part", "0", "q8_0"},   {16, 32, 1000, "causal", "0", "q8_0"},
    {16, 32, 1000, "part", "0", "q8_0"},  {8, 32, 513, "tiles", "0", "q8_0"},
    {16, 32, 513, "tiles", "0", "q8_0"},
    {8, 33, 1000, "causal", "0", "f16"},  {16, 33, 1000, "causal", "0", "f16"},
    {8, 33, 1000, "tiles", "0", "f16"},   {16, 33, 1000, "part", "0", "f16"},
    {8,  3, 159, "none",    "0", "f16"},  {16, 4, 161, "bias",    "1", "f16"},
    {8,  6, 193, "corner",  "0", "f16"},  {16, 7, 257, "none",    "1", "q8_0"},
    {8,  8, 513, "bias",    "1", "f16"},  {16, 11, 319, "bias",   "0", "q8_0"},
    {8, 14, 515, "blocked", "1", "f16"},  {16, 15, 321, "gaps",   "0", "f16"},
    {8, 31, 639, "gaps",    "0", "q8_0"}, {16, 32, 512, "corner", "1", "f16"},
    {8, 33, 641, "none",    "1", "f16"},  {16, 35, 385, "bias",   "1", "f16"},
    {8, 32, 2048, "causal", "0", "f16"},  {16, 32, 2048, "causal", "0", "f16"},
    {8, 32, 2048, "causal", "0", "q8_0"}, {16, 32, 2048, "causal", "0", "q8_0"},
    {8,  2, 513, "bias", "1", "q8_0"},    {16, 2, 257, "causal", "0", "q8_0"},
    {16, 3, 319, "gaps", "0", "q8_0"},
};

static const Case * find_case(char ** args) {
    for (const auto & item : cases) {
        if (std::to_string(item.heads) == args[1] && std::to_string(item.rows) == args[2] &&
            std::to_string(item.history) == args[3] && std::strcmp(item.mask, args[4]) == 0 &&
            std::strcmp(item.sink, args[5]) == 0 && std::strcmp(item.type, args[6]) == 0) {
            return &item;
        }
    }
    return nullptr;
}

static float tolerance_of(const std::string & type) {
    return type == "q8_0" ? 2e-3f : 1e-4f;
}

static void print_plan() {
    for (const auto & item : cases) {
        // In these two shapes, each worker needs at least two key tiles per part.
        const int64_t base = item.heads / workers;
        const int64_t per_group = workers / (item.heads / group_size);
        const int64_t parts = item.history / tile >= 2 * per_group ? per_group : 1;
        const int64_t split = parts > 1 ? group_size : base;
        std::printf("%d %d %d %s %s %s %d %.9g %lld %lld %lld\n", item.heads, item.rows, item.history,
                    item.mask, item.sink, item.type, item.rows * item.heads * dim, tolerance_of(item.type),
                    (long long) base, (long long) split, (long long) parts);
    }
    std::printf("end %zu\n", std::size(cases));
    std::exit(0);
}

// Repeat the keys and values. The reference reads one period.
static void fill(ggml_tensor * tensor, const std::vector<float> & rows, int n, int kv, ggml_type format) {
    for (int i = 0; i < n; ++i) {
        const float * src = rows.data() + (i % period) * kv * dim;
        void * dst = (char *) tensor->data + (size_t) i * tensor->nb[1];
        if (format == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, kv * dim);
        } else {
            ggml_get_type_traits(format)->from_float_ref(src, dst, kv * dim);
        }
    }
}

// Sum the mask weights of equal keys before the double precision dot product.
static void mask_weights(const ggml_tensor * mask, int tq, int n, double * weights) {
    const auto * row = mask ? (const ggml_fp16_t *) ((const char *) mask->data + tq * mask->nb[1]) : nullptr;
    std::fill_n(weights, period, 0.);
    for (int i = 0; i < n; ++i) {
        weights[i % period] += row ? std::exp(double(ggml_fp16_to_fp32(row[i]))) : 1.;
    }
}

static std::vector<float> reference(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
                                    const ggml_tensor * mask, const ggml_tensor * sinks, int heads, int rows, int n,
                                    float cap) {
    const int kv = heads / group_size;
    const auto * k_traits = ggml_get_type_traits(k->type);
    const auto * v_traits = ggml_get_type_traits(v->type);
    std::vector<float> keys(period * kv * dim), values(period * kv * dim);
    for (int t = 0; t < period; ++t) {
        for (int j = 0; j < kv; ++j) {
            k_traits->to_float((const char *) k->data + t * k->nb[1] + j * k->nb[2],
                               keys.data() + (t * kv + j) * dim, dim);
            v_traits->to_float((const char *) v->data + t * v->nb[1] + j * v->nb[2],
                               values.data() + (t * kv + j) * dim, dim);
        }
    }
    const float * q_data = (const float *) q->data;
    const float * sink_data = sinks ? (const float *) sinks->data : nullptr;
    std::vector<float> out((size_t) rows * heads * dim);
    double weights[period];
    for (int tq = 0; tq < rows; ++tq) {
        mask_weights(mask, tq, n, weights);
        for (int h = 0; h < heads; ++h) {
            const float * x = q_data + (h * rows + tq) * dim;
            double total = 0., y[dim] = {};
            for (int t = 0; t < period; ++t) {
                if (weights[t] == 0.) {
                    continue;
                }
                const float * key = keys.data() + (t * kv + h / group_size) * dim;
                const float * value = values.data() + (t * kv + h / group_size) * dim;
                double dot = 0.;
                for (int j = 0; j < dim; ++j) {
                    dot += double(x[j]) * key[j];
                }
                const double score = dot / std::sqrt(double(dim));
                const double weight = weights[t] * std::exp(cap ? cap * std::tanh(score / cap) : score);
                total += weight;
                for (int j = 0; j < dim; ++j) {
                    y[j] += weight * value[j];
                }
            }
            float * dst_row = out.data() + (tq * heads + h) * dim;
            if (total == 0.) {
                continue;
            }
            if (sinks) {
                total += std::exp(double(sink_data[h]));
            }
            for (int j = 0; j < dim; ++j) {
                dst_row[j] = float(y[j] / total);
            }
        }
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--plan") {
        print_plan();
    }
    const Case * item = argc == 7 ? find_case(argv) : nullptr;
    if (!item) {
        std::fprintf(stderr, "Use stripes HEADS ROWS HISTORY MASK SINK TYPE. See stripes --plan.\n");
        return 2;
    }
    const int heads = item->heads, rows = item->rows, n = item->history;
    const int kv = heads / group_size;
    const bool use_sinks = std::string(item->sink) == "1";
    const bool q8 = std::string(item->type) == "q8_0";
    const float tolerance = tolerance_of(item->type);
    const ggml_type format = q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    ggml_cpu_init();
    auto * ctx = ggml_init({32 * 1024 * 1024 + 2 * ggml_row_size(format, dim) * n * kv, nullptr, false});
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, rows, heads, 1);
    auto * k = ggml_new_tensor_4d(ctx, format, dim, n, kv, 1);
    auto * v = ggml_new_tensor_4d(ctx, format, dim, n, kv, 1);
    const std::string mask_kind = item->mask;
    auto * mask = mask_kind == "none" ? nullptr : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, rows, 1, 1);
    uint32_t seed = 42;
    auto draw = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 24) - 128) / 128.f;
    };
    std::generate_n((float *) q->data, ggml_nelements(q), draw);
    std::vector<float> key_rows(period * kv * dim), value_rows(period * kv * dim);
    std::generate(key_rows.begin(), key_rows.end(), draw);
    std::generate(value_rows.begin(), value_rows.end(), draw);
    k->nb[2] = v->nb[2] = ggml_row_size(format, dim);
    k->nb[1] = v->nb[1] = kv * k->nb[2];
    fill(k, key_rows, n, kv, format);
    fill(v, value_rows, n, kv, format);
    for (int tq = 0; mask && tq < rows; ++tq) {
        const int visible = n - rows + tq + 1;
        for (int i = 0; i < n; ++i) {
            bool keep = i < visible;
            if (mask_kind == "tiles") {
                keep = keep && (i / tile) % 2 == 0;
            } else if (mask_kind == "part") {
                keep = keep && i < n / 2;
            } else if (mask_kind == "rows") {
                keep = keep && tq % 3 != 1;
            }
            float value = keep ? 0.f : -INFINITY;
            if (mask_kind == "bias") {
                value = i % 5 == tq % 5 ? -INFINITY : float((i + tq) % 13 - 6) / 4;
            } else if (mask_kind == "blocked") {
                value = -INFINITY;
            } else if (mask_kind == "corner") {
                value = tq == rows - 1 && i == n - 1 ? 0.f : -INFINITY;
            } else if (mask_kind == "gaps") {
                value = tq % 13 == 4 ? -INFINITY : -0.f;
            }
            ((ggml_fp16_t *) mask->data)[tq * n + i] = ggml_fp32_to_fp16(value);
        }
    }
    ggml_tensor * sinks = nullptr;
    if (use_sinks) {
        sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
        for (int h = 0; h < heads; ++h) {
            ((float *) sinks->data)[h] = 3.f * draw();
        }
    }
    const float cap = mask_kind == "bias" || mask_kind == "none" ? 4.f : 0.f;
    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f / std::sqrt(float(dim)), 0, cap);
    std::fill_n((float *) dst->data, ggml_nelements(dst), NAN);
    dst->src[4] = sinks;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    auto plan = ggml_graph_plan(graph, workers, nullptr);
    std::vector<unsigned char> work(plan.work_size, 0xff);
    plan.work_data = work.data();
    const auto expected = reference(q, k, v, mask, sinks, heads, rows, n, cap);
    GGML_ASSERT(pthread_barrier_init(&barrier, nullptr, workers) == 0);
    std::atomic<bool> failed{false};
    using Clock = std::chrono::steady_clock;
    Clock::time_point start[workers], finish[workers];
    std::vector<std::thread> pool;
    for (int id = 0; id < workers; ++id) {
        pool.emplace_back([&, id] {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(id, &set);
            GGML_ASSERT(pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0);
            ggml_compute_params args{id, workers, plan.work_size, plan.work_data, nullptr, false};
            if (!forward_flash_attn_ext_f16_tiled_wide_gqa(&args, dst)) {
                failed = true;
            }
            pthread_barrier_wait(&barrier);
            if (!id) {
                std::fill_n((float *) dst->data, ggml_nelements(dst), NAN);
            }
            pthread_barrier_wait(&barrier);
            start[id] = Clock::now();
            if (!forward_flash_attn_ext_f16_tiled_wide_gqa(&args, dst)) {
                failed = true;
            }
            finish[id] = Clock::now();
        });
    }
    for (auto & thread : pool) {
        thread.join();
    }
    pthread_barrier_destroy(&barrier);
    if (failed) {
        std::fprintf(stderr, "The wide GQA kernel did not accept this shape.\n");
        return 1;
    }
    const float * out = (const float *) dst->data;
    float error = 0.f;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float diff = std::fabs(out[i] - expected[i]);
        if (!(diff <= tolerance)) {
            std::fprintf(stderr, "Mismatch at %zu: %.9g vs %.9g\n", i, out[i], expected[i]);
            return 1;
        }
        error = std::max(error, diff);
    }
    std::printf("history %d %d %d %s %s %s %zu %.9g\n", heads, rows, n, item->mask, item->sink, item->type,
                expected.size(), error);
    const auto elapsed = *std::max_element(finish, finish + workers) - *std::min_element(start, start + workers);
    std::printf("elapsed_ns %lld\n", (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    ggml_free(ctx);
}
