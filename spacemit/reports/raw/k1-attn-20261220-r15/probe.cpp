// Compile this file with the isolated r7 attention source.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

constexpr int workers = 8, group_size = 4, queries = 32, dim = 256;
constexpr int period = 131;
constexpr float tolerance = 1e-4f;
enum Stage { Mask, Transpose, Dot, Softmax, CopyV, Product, Stages };
using Clock = std::chrono::steady_clock;

struct alignas(64) Probe {
    const _Float16 * keys;
    float * values;
    float maxima[group_size][queries], totals[group_size][queries];
    double ns[Stages] = {};
    Clock::time_point begin, finish, stamp;
    void start() { stamp = Clock::now(); }
    void mark(Stage s) {
        auto now = Clock::now();
        ns[s] += std::chrono::duration<double, std::nano>(now - stamp).count();
        stamp = now;
    }
};

#include "instrumented.cpp"

using namespace spacemit_kernels::rvv;
constexpr int tile = ggml_fa_tile_config::KV;

static void merge(Probe * probes, int id, int heads, float * out) {
    const int parts = workers * group_size / heads;
    for (int i = id; i < heads * queries; i += workers) {
        int row = i / heads, h = i % heads, g = h % group_size;
        auto * p = probes + h / group_size * parts;
        float top = -INFINITY;
        for (int t = 0; t < parts; ++t) top = std::max(top, p[t].maxima[g][row]);
        float total = 0;
        float * y = out + i * dim;
        std::fill_n(y, dim, 0.f);
        for (int t = 0; t < parts; ++t) {
            const float weight = std::exp(p[t].maxima[g][row] - top);
            total += weight * p[t].totals[g][row];
            const float * x = p[t].values + (g * queries + row) * dim;
            for (int j = 0; j < dim; ++j) y[j] += weight * x[j];
        }
        for (int j = 0; j < dim; ++j) y[j] /= total;
    }
}

// Count equal rows in the causal prefix. Use double precision for the reference.
static void reference(const float * q, const _Float16 * k, const _Float16 * v,
                      int heads, int n, float * out) {
    const int kv = heads / group_size;
    for (int row = 0; row < queries; ++row) {
        int visible = n - queries + row + 1;
        for (int h = 0; h < heads; ++h) {
            const float * x = q + (h * queries + row) * dim;
            double y[dim] = {}, sum = 0;
            for (int t = 0; t < period; ++t) {
                const int copies = (visible + period - 1 - t) / period;
                int offset = (t * kv + h / group_size) * dim;
                double dot = 0;
                for (int j = 0; j < dim; ++j) dot += double(x[j]) * k[offset + j];
                double weight = copies * std::exp(dot / std::sqrt(double(dim)));
                for (int j = 0; j < dim; ++j) y[j] += weight * v[offset + j];
                sum += weight;
            }
            for (int j = 0; j < dim; ++j) *out++ = float(y[j] / sum);
        }
    }
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Use probe HEADS HISTORY MODE.\n");
        return 2;
    }
    std::string model = argv[1], length = argv[2], mode = argv[3];
    if ((model != "8" && model != "16") ||
        (length != "256" && length != "8192" && length != "16384" && length != "32768") ||
        (mode != "base" && mode != "profile" && mode != "packed" && mode != "split")) {
        std::fprintf(stderr, "Invalid probe shape or mode.\n");
        return 2;
    }
    const int heads = std::stoi(model), n = std::stoi(length), kv = heads / group_size;
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, queries, heads, 1);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dim, n, kv, 1);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dim, n, kv, 1);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, queries, 1, 1);
    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f / std::sqrt(float(dim)), 0, 0);
    std::vector<float> x(ggml_nelements(q)), y(ggml_nelements(dst), NAN), expected(y.size());
    std::vector<_Float16> keys(ggml_nelements(k)), values(keys.size()), masks(ggml_nelements(mask));
    q->data = x.data();
    k->data = keys.data();
    v->data = values.data();
    mask->data = masks.data();
    dst->data = y.data();
    // The heads of each history token are contiguous in the model cache.
    k->nb[2] = v->nb[2] = dim * sizeof(_Float16);
    k->nb[1] = v->nb[1] = kv * k->nb[2];
    uint32_t seed = 42;
    auto draw = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 24) - 128) / 128.f;
    };
    for (float & a : x) a = draw();
    const int cycle = period * kv * dim;
    for (int i = 0; i < n * kv * dim; ++i) {
        keys[i] = i < cycle ? draw() : keys[i % cycle];
        values[i] = i < cycle ? draw() : values[i % cycle];
    }
    for (int row = 0; row < queries; ++row) {
        for (int i = n - queries + row + 1; i < n; ++i) masks[row * n + i] = -INFINITY;
    }
    reference(x.data(), keys.data(), values.data(), heads, n, expected.data());

    std::vector<_Float16> cache;
    double build_ms = 0;
    if (mode == "packed") {
        cache.resize(keys.size());
        auto start = Clock::now();
        for (int h = 0; h < kv; ++h) {
            for (int i = 0; i + tile < n; i += tile) {
                rvv_transposed_s16_mn_to_nm((int8_t *) (cache.data() + (h * n + i) * dim),
                    tile * sizeof(_Float16), (int8_t *) (keys.data() + (i * kv + h) * dim),
                    k->nb[1], tile, dim);
            }
        }
        build_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    Probe probes[workers]{};
    std::vector<unsigned char> work(workers * 512 * 1024);
    pthread_barrier_t barrier;
    GGML_ASSERT(pthread_barrier_init(&barrier, nullptr, workers) == 0);
    auto run = [&](int id) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(id, &set);
        GGML_ASSERT(pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0);
        ggml_compute_params args{id, workers, work.size(), work.data(), nullptr, false};
        Probe & p = probes[id];
        p.keys = cache.data();
        auto fn = probe_attention<false, false, false>;
        if (mode == "profile") fn = probe_attention<true, false, false>;
        if (mode == "packed") fn = probe_attention<false, false, true>;
        if (mode == "split") fn = probe_attention<false, true, false>;
        // Warm up once. Reset the output before the timed call.
        for (int pass = 0; pass < 2; ++pass) {
            pthread_barrier_wait(&barrier);
            if (id == 0) std::fill(y.begin(), y.end(), NAN);
            std::fill_n(p.ns, Stages, 0.);
            pthread_barrier_wait(&barrier);
            p.begin = Clock::now();
            GGML_ASSERT(fn(&args, dst, p));
            if (mode == "split") {
                pthread_barrier_wait(&barrier);
                merge(probes, id, heads, y.data());
            }
            p.finish = Clock::now();
        }
    };
    std::vector<std::thread> pool;
    for (int id = 0; id < workers; ++id) pool.emplace_back(run, id);
    for (auto & thread : pool) thread.join();
    pthread_barrier_destroy(&barrier);
    auto first = probes[0].begin, last = probes[0].finish;
    double times[Stages] = {};
    for (const auto & p : probes) {
        first = std::min(first, p.begin);
        last = std::max(last, p.finish);
        for (int i = 0; i < Stages; ++i) times[i] += p.ns[i];
    }
    float error = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        float diff = std::fabs(y[i] - expected[i]);
        if (!(diff <= tolerance)) {
            std::fprintf(stderr, "Mismatch at %zu: %.9g vs %.9g\n", i, y[i], expected[i]);
            return 1;
        }
        error = std::max(diff, error);
    }
    std::printf("%s %d %d %zu %.9g %.6f %.6f", mode.c_str(), heads, n, y.size(), error,
                std::chrono::duration<double, std::milli>(last - first).count(), build_ms);
    for (double ns : times) std::printf(" %.6f", ns / 1e6);
    std::puts("");
    ggml_free(ctx);
}
