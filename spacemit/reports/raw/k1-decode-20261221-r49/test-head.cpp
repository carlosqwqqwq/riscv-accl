// Check the output and layer projections against scalar dot products.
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
#include <cstring>
#include <vector>

namespace {
constexpr int threads = 8;
struct Shape {
    const char * id;
    int k, n;
    const char * name;
    int overlap = 0;
};

constexpr int vocab = 248320;
constexpr Shape shapes[] = {
    {"2B", 2048, vocab, "token_embd.weight"},
    {"4B", 2560, vocab, "token_embd.weight"},
    // At 3/16 the RVV cores take 64 and 448 columns during prefill.
    {"key", 2048, 512, "blk.0.attn_k.weight", 192},
    {"attention", 2560, 2560, "blk.0.attn_output.weight", 832},
    {"draft", 2048, 65536, "token_embd.weight"},
    {"other", 256, vocab, "token_embd.weight"},
    {"name", 2048, vocab, "other.weight"},
};

struct Job {
    ggml_tensor * op;
    std::vector<uint8_t> work;
    bool split;
    bool single_team;
};

void run(int id, int nth, void * data) {
    auto & job = *static_cast<Job *>(data);
    const int cores = nth / 2;
    ggml_compute_params args{id, job.single_team ? cores : nth, job.work.size(), job.work.data(), nullptr, false};
    if (job.single_team && id >= cores) {
        spacemit_spert_grid_sync();
        return;
    }
    if (job.split) {
        // The graph can request zero output rows before the last prompt batch.
        ggml_tensor empty = *job.op, x = *job.op->src[1];
        empty.ne[1] = x.ne[1] = 0;
        empty.src[1] = &x;
        GGML_ASSERT(!spine_k1_split_ffn(&args, &empty, cores));
    }
    const bool split = spine_k1_split_ffn(&args, job.op, cores);
    if (split != job.split) {
        std::fprintf(stderr, "Unexpected dispatch on worker %d. Split = %d.\n", id, int(split));
        std::_Exit(1);
    }
    if (!split && id < cores) {
        args.nth = cores;
        spacemit_spert_set_active_group(1);
        GGML_ASSERT(ggml_cpu_extra_compute_forward(&args, job.op));
        spacemit_spert_set_active_group(0);
    }
    spacemit_spert_grid_sync();
}

enum class Layout { plain, packed, compact, single, strided };

int check(const Shape & s, Layout layout, int rows) {
    const bool packed = layout == Layout::packed;
    const bool compact = layout != Layout::plain && !packed;
    const bool edge = compact && !s.overlap;
    const bool strided = layout == Layout::strided;
    ggml_cpu_init();
    ggml_context * weights = ggml_init({1024 * 1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_0, s.k, s.n);
    ggml_set_name(w, s.name);
    auto * type = ggml_backend_cpu_riscv64_spacemit_buffer_type();
    const size_t bytes = ggml_backend_buft_get_alloc_size(type, w);
    const size_t raw_bytes = size_t(s.n) * s.k / QK4_0 * sizeof(block_q4_0);
    const int extra_columns = packed ? s.n / 2 : (compact ? s.overlap : 0);
    GGML_ASSERT(bytes == raw_bytes + raw_bytes / s.n * extra_columns);
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(weights, type);
    GGML_ASSERT(buf);
    const int blocks = s.k / QK4_0;
    uint32_t seed = 42;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 16;
    };
    std::vector<block_q4_0> raw(s.n * blocks);
    for (auto & block : raw) {
        block.d = ggml_fp32_to_fp16(float(1 + next() % 4) / 128);
        for (auto & q : block.qs) {
            q = uint8_t(next());
        }
    }
    // Isolate one block in the last RVV column. Its integer sum is 32 * (-128) * (-8).
    constexpr float tiny = 1e-37f;
    if (edge) {
        for (int c = 0; c < s.n; ++c) {
            raw[c * blocks].d = 0;
        }
        auto * last = raw.data() + (s.n - 1) * blocks;
        std::fill_n(last, blocks, block_q4_0{});
        last->d = ggml_fp32_to_fp16(1.f);
    }
    const auto * original = w->extra;
    ggml_backend_tensor_set(w, raw.data(), 0, raw_bytes);
    GGML_ASSERT((original != w->extra) == (layout != Layout::plain));
    auto * ctx = ggml_init({raw_bytes / 16 + 1024 * 1024, nullptr, false});
    const int stride = s.k + (strided ? QK4_0 : 0);
    auto * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, stride, rows);
    auto * x = strided ? ggml_view_2d(ctx, storage, s.k, rows, stride * sizeof(float), 0) : storage;
    auto * input = static_cast<float *>(x->data);
    for (int r = 0; r < rows; ++r) {
        auto * row = input + r * stride;
        // Each ordinary block has an exact input scale of 1/128.
        for (int i = 0; i < s.k; ++i) {
            row[i] = (i % QK4_0 == 0 ? 127 : int(next() % 255) - 127) / 128.f;
        }
        if (edge) {
            std::fill_n(row, QK4_0, -tiny);
        }
        std::fill(row + s.k, row + stride, NAN);
    }
    const bool split = layout == Layout::compact || (packed && (rows == 1 || s.overlap));
    Job job{ggml_mul_mat(ctx, w, x), {}, split, layout == Layout::single};
    auto * out = static_cast<float *>(job.op->data);
    std::fill_n(out, rows * s.n, NAN);
    size_t size;
    GGML_ASSERT(ggml_cpu_extra_work_size(threads, job.op, &size));
    job.work.resize(size);
    GGML_ASSERT(spacemit_spert_launch_graph_kernel(run, &job, threads) == 0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < s.n; ++c) {
            float sum = 0;
            for (int b = 0; b < blocks; ++b) {
                const auto & block = raw[c * blocks + b];
                const float * a = input + r * stride + b * QK4_0;
                float dot = 0;
                for (int j = 0; j < QK4_0 / 2; ++j) {
                    dot += a[j] * ((block.qs[j] & 15) - 8) + a[j + QK4_0 / 2] * ((block.qs[j] >> 4) - 8);
                }
                sum += ggml_fp16_to_fp32(block.d) * dot;
            }
            if (edge && c == s.n - 1) {
                sum = 32768.f * (tiny * (1.f / 127.f));
            }
            if (out[r * s.n + c] != sum) {
                std::fprintf(stderr, "Mismatch at (%d, %d). Got %.9g. Expected %.9g.\n", r, c, out[r * s.n + c], sum);
                return 1;
            }
        }
    }
    std::printf("K=%d N=%d rows=%d split=%d extra=%zu checked=%d errors=0\n",
                s.k, s.n, rows, int(job.split), bytes - raw_bytes, rows * s.n);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(weights);
    return 0;
}
}

int main(int argc, char ** argv) {
    if (argc == 4 && (!std::strcmp(argv[3], "1") || !std::strcmp(argv[3], "2"))) {
        constexpr struct { const char * name; Layout layout; } modes[] = {
            {"plain", Layout::plain}, {"packed", Layout::packed}, {"compact", Layout::compact},
            {"single", Layout::single}, {"strided", Layout::strided},
        };
        const int rows = argv[3][0] - '0';
        for (const auto & mode : modes) {
            if (std::strcmp(argv[2], mode.name) || (mode.layout == Layout::strided && rows != 2)) {
                continue;
            }
            for (const auto & s : shapes) {
                if (!std::strcmp(argv[1], s.id)) {
                    return check(s, mode.layout, rows);
                }
            }
        }
    }
    std::fprintf(stderr, "Use test-head {2B|4B|key|attention|draft|other|name} {plain|packed|compact|single|strided} {1|2}. Use 2 for strided.\n");
    return 2;
}
