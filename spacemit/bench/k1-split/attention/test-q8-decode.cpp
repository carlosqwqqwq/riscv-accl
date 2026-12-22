// Verify the wide GQA Q8_0 decode attention kernel against a double sum.
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kDim       = 256;
constexpr int kGroupSize = 4;
constexpr int kWorkers   = 8;
constexpr float kTol     = 2e-3f;

struct ShapeSpec {
    int heads;
    int n;
    const char * mask_mode;
    const char * value_mode;
};

static uint32_t next_rand(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static float draw_unit(uint32_t & state) {
    return (static_cast<int>(next_rand(state) >> 16) - 32768) / 32768.0f;
}

static std::vector<float> reference(const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * v, const ggml_tensor * mask) {
    const int heads = static_cast<int>(q->ne[2]);
    const int n     = static_cast<int>(k->ne[1]);
    std::vector<float> result(static_cast<size_t>(heads) * kDim, 0.0f);
    auto unpack = ggml_get_type_traits(k->type)->to_float;
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    for (int h = 0; h < heads; ++h) {
        const float * qh = static_cast<const float *>(q->data) + h * kDim;
        const ggml_fp16_t * mh = mask
            ? reinterpret_cast<const ggml_fp16_t *>(
                static_cast<const char *>(mask->data) + (h % mask->ne[2]) * mask->nb[2])
            : nullptr;
        double max_score = -INFINITY;
        std::vector<double> scores(n, -INFINITY);
        std::vector<float> vals(static_cast<size_t>(n) * kDim);
        for (int t = 0; t < n; ++t) {
            const double mv = mh ? static_cast<double>(ggml_fp16_to_fp32(mh[t])) : 0.0;
            if (mv == -INFINITY) {
                continue;
            }
            const size_t off = static_cast<size_t>(t) * k->nb[1] + (h / kGroupSize) * k->nb[2];
            float key[kDim];
            unpack(static_cast<const char *>(k->data) + off, key, kDim);
            unpack(static_cast<const char *>(v->data) + off, vals.data() + static_cast<size_t>(t) * kDim, kDim);
            double dot = 0.0;
            for (int j = 0; j < kDim; ++j) {
                dot += static_cast<double>(qh[j]) * static_cast<double>(key[j]);
            }
            const double s = dot * scale + mv;
            scores[t] = s;
            if (s > max_score) {
                max_score = s;
            }
        }
        if (!(max_score > -INFINITY)) {
            continue;
        }
        double total = 0.0;
        double acc[kDim] = {};
        for (int t = 0; t < n; ++t) {
            if (!(scores[t] > -INFINITY)) {
                continue;
            }
            const double w = std::exp(scores[t] - max_score);
            total += w;
            const float * vt = vals.data() + static_cast<size_t>(t) * kDim;
            for (int j = 0; j < kDim; ++j) {
                acc[j] += w * static_cast<double>(vt[j]);
            }
        }
        float * out = result.data() + h * kDim;
        for (int j = 0; j < kDim; ++j) {
            out[j] = static_cast<float>(acc[j] / total);
        }
    }
    return result;
}

static bool run_case(const ShapeSpec & spec, ggml_type format, float tol,
        float & max_err_out, size_t & checked_out) {
    const int heads = spec.heads;
    const int n     = spec.n;
    const int kv    = heads / kGroupSize;
    const std::string mask_mode(spec.mask_mode);
    const std::string value_mode(spec.value_mode);

    const size_t kv_bytes = 2 * ggml_row_size(format, kDim) * static_cast<size_t>(n) * kv;
    const size_t mem_size = 16 * 1024 * 1024 + kv_bytes;
    ggml_context * ctx = ggml_init({mem_size, nullptr, false});
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed for heads=%d n=%d\n", heads, n);
        return false;
    }

    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDim, 1, heads, 1);
    auto * k = ggml_new_tensor_4d(ctx, format, kDim, n, kv, 1);
    auto * v = ggml_new_tensor_4d(ctx, format, kDim, n, kv, 1);
    ggml_tensor * mask = nullptr;
    if (mask_mode != "none") {
        const int64_t m_heads = (mask_mode == "per_head") ? heads : 1;
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, 1, m_heads, 1);
        for (int64_t mh = 0; mh < m_heads; ++mh) {
            auto * row = reinterpret_cast<ggml_fp16_t *>(
                static_cast<char *>(mask->data) + mh * mask->nb[2]);
            for (int t = 0; t < n; ++t) {
                float mv = 0.0f;
                if (mask_mode == "causal_tail") {
                    const int keep = std::max(1, n - 5);
                    mv = (t < keep) ? 0.0f : -INFINITY;
                } else if (mask_mode == "all_masked_tile") {
                    mv = (t >= 16 && t < 32) ? -INFINITY : 0.0f;
                } else if (mask_mode == "all_masked_head") {
                    mv = -INFINITY;
                } else if (mask_mode == "per_head") {
                    if (mh % 4 == 1) {
                        mv = -INFINITY;
                    } else if (t % 7 == static_cast<int>(mh % 7)) {
                        mv = -INFINITY;
                    } else {
                        mv = static_cast<float>((t + mh) % 5 - 2) * 0.25f;
                    }
                } else if (mask_mode == "finite_bias") {
                    mv = static_cast<float>((t % 9) - 4) * 0.5f;
                }
                row[t] = ggml_fp32_to_fp16(mv);
            }
        }
    }

    uint32_t seed = 42u + static_cast<uint32_t>(heads * 131 + n * 17);
    auto * qdata = static_cast<float *>(q->data);
    const size_t q_elems = static_cast<size_t>(ggml_nelements(q));
    for (size_t i = 0; i < q_elems; ++i) {
        if (value_mode == "high_q") {
            qdata[i] = draw_unit(seed) * 12.0f;
        } else if (value_mode == "ramp") {
            qdata[i] = 1.0f;
        } else {
            qdata[i] = draw_unit(seed);
        }
    }

    std::vector<float> buf(static_cast<size_t>(ggml_nelements(k)));
    for (int tv = 0; tv < 2; ++tv) {
        ggml_tensor * tensor = (tv == 0) ? k : v;
        for (int t = 0; t < n; ++t) {
            for (int g = 0; g < kv; ++g) {
                float * dst_row = buf.data() + (static_cast<size_t>(t) * kv + g) * kDim;
                for (int d = 0; d < kDim; ++d) {
                    if (value_mode == "ramp" && tv == 0) {
                        dst_row[d] = (static_cast<float>(t) / std::max(1, n - 1)) * 4.0f - 2.0f
                            + draw_unit(seed) * 0.05f;
                    } else {
                        dst_row[d] = draw_unit(seed);
                    }
                }
            }
        }
        if (format == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(buf.data(), static_cast<ggml_fp16_t *>(tensor->data), buf.size());
        } else {
            ggml_get_type_traits(format)->from_float_ref(buf.data(), tensor->data, buf.size());
        }
        tensor->nb[2] = ggml_row_size(format, kDim);
        tensor->nb[1] = tensor->nb[2] * kv;
    }

    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(static_cast<float>(kDim)), 0.0f, 0.0f);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    auto plan = ggml_graph_plan(graph, kWorkers, nullptr);
    std::vector<unsigned char> work(plan.work_size, 0xff);
    plan.work_data = work.data();

    const auto expected = reference(q, k, v, mask);
    auto * out = static_cast<float *>(dst->data);
    std::fill_n(out, expected.size(), NAN);

    const ggml_status st = ggml_graph_compute(graph, &plan);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ggml_graph_compute failed (%d) for heads=%d n=%d\n", st, heads, n);
        ggml_free(ctx);
        return false;
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float diff = std::fabs(out[i] - expected[i]);
        if (!std::isfinite(out[i]) || !(diff <= tol)) {
            std::fprintf(stderr, "Mismatch heads=%d n=%d mask=%s val=%s idx=%zu: got=%.9g ref=%.9g diff=%.9g\n",
                heads, n, spec.mask_mode, spec.value_mode, i, out[i], expected[i], diff);
            ggml_free(ctx);
            return false;
        }
        if (mask_mode == "all_masked_head" && out[i] != 0.0f) {
            std::fprintf(stderr, "Expected exact zero for all_masked_head at idx=%zu: got=%.9g\n", i, out[i]);
            ggml_free(ctx);
            return false;
        }
        max_err = std::max(max_err, diff);
    }

    max_err_out = std::max(max_err_out, max_err);
    checked_out += expected.size();
    ggml_free(ctx);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    constexpr float kF16Tol = 1e-4f;
    ggml_cpu_init();
    bool use_f16 = false;
    bool trace_check = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--f16") {
            use_f16 = true;
        } else if (arg == "--trace-check") {
            trace_check = true;
        } else {
            std::fprintf(stderr, "Unknown option: %s\nUsage: %s [--f16] [--trace-check]\n",
                         arg.c_str(), argv[0]);
            return 2;
        }
    }
    const ggml_type format = use_f16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;

    if (trace_check) {
        float max_err = 0.0f;
        size_t checked = 0;
        const ShapeSpec spec = {16, 256, "zeros", "std"};
        setenv("SPINE_K1_TRACE", "1", 1);
        const bool ok = run_case(spec, format, use_f16 ? kF16Tol : kTol, max_err, checked);
        unsetenv("SPINE_K1_TRACE");
        if (!ok) {
            return 1;
        }
        std::printf("TRACE_CHECK type=%s ok checked=%zu max_err=%.9g\n",
            use_f16 ? "f16" : "q8_0", checked, max_err);
        return 0;
    }

    const int lengths[] = {
        1, 7, 15, 16, 17, 31, 32, 63,
        64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000
    };
    const int head_counts[] = {8, 16, 24};

    std::vector<ShapeSpec> cases;
    for (int heads : head_counts) {
        for (int n : lengths) {
            cases.push_back({heads, n, "zeros", "std"});
        }
    }
    cases.push_back({8,  129, "none",            "std"});
    cases.push_back({16, 129, "none",            "std"});
    cases.push_back({24, 129, "none",            "std"});
    cases.push_back({8,  129, "causal_tail",     "std"});
    cases.push_back({16, 257, "causal_tail",     "std"});
    cases.push_back({8,  129, "all_masked_tile", "std"});
    cases.push_back({16, 129, "all_masked_tile", "std"});
    cases.push_back({8,   31, "all_masked_head", "std"});
    cases.push_back({16, 129, "all_masked_head", "std"});
    cases.push_back({8,  129, "per_head",        "std"});
    cases.push_back({16, 257, "per_head",        "std"});
    cases.push_back({24, 129, "per_head",        "std"});
    cases.push_back({8,  129, "finite_bias",     "std"});
    cases.push_back({16, 257, "finite_bias",     "std"});
    cases.push_back({8,  257, "zeros",           "high_q"});
    cases.push_back({16, 257, "zeros",           "high_q"});
    cases.push_back({24, 257, "zeros",           "high_q"});
    cases.push_back({8,  257, "zeros",           "ramp"});
    cases.push_back({16, 257, "zeros",           "ramp"});
    cases.push_back({16,  33, "zeros",           "high_q"});
    cases.push_back({16,  33, "zeros",           "ramp"});

    float max_err = 0.0f;
    size_t checked = 0;
    for (const auto & spec : cases) {
        const float tol = (use_f16 && std::string(spec.value_mode) != "high_q") ? kF16Tol : kTol;
        if (!run_case(spec, format, tol, max_err, checked)) {
            return 1;
        }
    }
    std::printf("%s_DECODE_OK cases=%zu checked=%zu max_err=%.9g tol=%.9g\n",
        use_f16 ? "F16" : "Q8", cases.size(), checked, max_err, use_f16 ? kF16Tol : kTol);
    return 0;
}
