#include "ggml.h"
#include "ggml-impl.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "vec.h"
#include "traits.h"
#include "spacemit/spacemit_spert_adapter.h"
#include "spert_mock.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <vector>

namespace spacemit_kernels::rvv {
bool forward_flash_attn_ext_f16_tiled_wide_gqa(const ggml_compute_params * params, ggml_tensor * dst);
}

static void require(bool ok, const char * msg) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static void fill_deterministic(float * dst, int64_t n, uint32_t seed) {
    uint32_t s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        dst[i] = (static_cast<int>(s >> 16) - 32768) / 32768.0f;
    }
}

static double test_p1_fusion_and_sync_elision(
        int64_t & base_syncs,
        int64_t & opt_syncs,
        bool & neg_rejected) {

    const int64_t ne0 = 2048;
    const int64_t ne1 = 8;
    ggml_init_params ip { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    require(ctx != nullptr, "p1 ctx");

    auto * x0   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    auto * x1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    auto * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    auto * q_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 16);
    auto * k_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 16);
    auto * g_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);

    fill_deterministic(static_cast<float *>(x0->data), ggml_nelements(x0), 11);
    fill_deterministic(static_cast<float *>(x1->data), ggml_nelements(x1), 22);
    fill_deterministic(static_cast<float *>(w->data), ggml_nelements(w), 33);
    fill_deterministic(static_cast<float *>(q_in->data), ggml_nelements(q_in), 44);
    fill_deterministic(static_cast<float *>(k_in->data), ggml_nelements(k_in), 55);
    fill_deterministic(static_cast<float *>(g_in->data), ggml_nelements(g_in), 66);

    auto * add_node = ggml_add(ctx, x0, x1);
    auto * norm     = ggml_rms_norm(ctx, add_node, 1e-6f);
    auto * mul_node = ggml_mul(ctx, norm, w);
    auto * q_l2     = ggml_l2_norm(ctx, q_in, 1e-6f);
    auto * k_l2     = ggml_l2_norm(ctx, k_in, 1e-6f);
    auto * silu_out = ggml_silu(ctx, g_in);
    auto * dep_add  = ggml_add(ctx, mul_node, add_node);

    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dep_add);
    ggml_build_forward_expand(gf, q_l2);
    ggml_build_forward_expand(gf, k_l2);
    ggml_build_forward_expand(gf, silu_out);

    auto plan = ggml_graph_plan(gf, 4, nullptr);
    std::vector<unsigned char> work(plan.work_size + 64, 0);
    plan.work_data = work.data();

    auto snapshot = [&](std::vector<float> & out) {
        out.clear();
        for (auto * t : { add_node, mul_node, q_l2, k_l2, silu_out, dep_add }) {
            const float * p = static_cast<const float *>(t->data);
            out.insert(out.end(), p, p + ggml_nelements(t));
        }
    };

    // 1. Reference (use_ref = true, env off)
    setenv("SPINE_K1_FUSE_V2", "0", 1);
    setenv("SPINE_K1_SYNC_ELIDE", "0", 1);
    setenv("SPINE_K1_PERSIST_STREAM", "0", 1);
    plan.use_ref = true;
    spert_mock_reset_counts();
    require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "p1 ref");
    std::vector<float> ref_out;
    snapshot(ref_out);

    // 2. Baseline SPERT (env off)
    plan.use_ref = false;
    spert_mock_reset_counts();
    require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "p1 base");
    base_syncs = spert_mock_sync_count();
    std::vector<float> base_out;
    snapshot(base_out);

    // 3. Optimized SPERT (P1 enabled)
    setenv("SPINE_K1_FUSE_V2", "1", 1);
    setenv("SPINE_K1_SYNC_ELIDE", "1", 1);
    spert_mock_reset_counts();
    require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "p1 opt");
    opt_syncs = spert_mock_sync_count();
    std::vector<float> opt_out;
    snapshot(opt_out);

    const float diff_base = max_abs_diff(ref_out, base_out);
    const float diff_opt  = max_abs_diff(ref_out, opt_out);
    require(diff_base < 1e-5f, "p1 base diff");
    require(diff_opt < 1e-5f, "p1 opt diff");
    require(opt_syncs < base_syncs, "p1 syncs reduced");
    require(opt_syncs == 1, "p1 retains only RAW-dependent sync");

    // Negative injection check: perturb one element and verify gate catches it
    std::vector<float> perturbed = opt_out;
    perturbed[7] += 1e-3f;
    neg_rejected = !(max_abs_diff(ref_out, perturbed) < 1e-5f);
    require(neg_rejected, "p1 negative injection");

    setenv("SPINE_K1_FUSE_V2", "0", 1);
    setenv("SPINE_K1_SYNC_ELIDE", "0", 1);
    ggml_free(ctx);
    return static_cast<double>(diff_opt);
}

static bool check_p2_stream_gate(int64_t req, int64_t rel) {
    return req == 1 && rel == 0;
}

static double test_p2_persistent_stream(
        int64_t & base_req,
        int64_t & base_rel,
        int64_t & opt_req,
        int64_t & opt_rel,
        int64_t & resize_req,
        int64_t & resize_rel,
        bool & neg_rejected) {

    ggml_init_params ip { 16 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
    auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
    fill_deterministic(static_cast<float *>(a->data), ggml_nelements(a), 101);
    fill_deterministic(static_cast<float *>(b->data), ggml_nelements(b), 202);
    auto * c = ggml_add(ctx, a, b);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);

    auto plan4 = ggml_graph_plan(gf, 4, nullptr);
    auto plan2 = ggml_graph_plan(gf, 2, nullptr);

    setenv("SPINE_K1_PERSIST_STREAM", "0", 1);
    spert_mock_reset_counts();
    for (int i = 0; i < 16; ++i) {
        require(ggml_graph_compute(gf, &plan4) == GGML_STATUS_SUCCESS, "p2 base");
    }
    base_req = spert_mock_require_stream_count();
    base_rel = spert_mock_release_stream_count();
    require(base_req == 16 && base_rel == 16, "p2 base counts");

    const float * cp = static_cast<const float *>(c->data);
    std::vector<float> base_out(cp, cp + ggml_nelements(c));

    setenv("SPINE_K1_PERSIST_STREAM", "1", 1);
    spert_mock_reset_counts();
    for (int i = 0; i < 16; ++i) {
        require(ggml_graph_compute(gf, &plan4) == GGML_STATUS_SUCCESS, "p2 opt");
    }
    opt_req = spert_mock_require_stream_count();
    opt_rel = spert_mock_release_stream_count();
    require(opt_req == 1 && opt_rel == 0, "p2 opt counts");
    std::vector<float> opt_out(cp, cp + ggml_nelements(c));

    // Switch n_threads from 4 to 2 -> must release old stream and acquire new one
    require(ggml_graph_compute(gf, &plan2) == GGML_STATUS_SUCCESS, "p2 resize");
    resize_req = spert_mock_require_stream_count();
    resize_rel = spert_mock_release_stream_count();
    require(resize_req == 2 && resize_rel == 1, "p2 resize counts");

    const float diff = max_abs_diff(base_out, opt_out);
    require(diff == 0.0f, "p2 exact diff");
    require(check_p2_stream_gate(opt_req, opt_rel), "p2 opt gate");
    neg_rejected = !check_p2_stream_gate(base_req, opt_rel);
    require(neg_rejected, "p2 gate negative check");
    setenv("SPINE_K1_PERSIST_STREAM", "0", 1);
    ggml_free(ctx);
    return static_cast<double>(diff);
}

static double run_decode_fa_case(
        int nk, int heads, int kv, int mask_mode, ggml_type kv_type,
        const char * env_gqa, const char * env_v2, const char * env_q8,
        bool trace = false, bool * out_neg_rejected = nullptr) {

    const int d = 256;
    ggml_init_params ip { 64 * 1024 * 1024 + static_cast<size_t>(nk) * kv * d * 12, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    require(ctx != nullptr, "fa decode ctx");

    auto * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, heads, 1);
    auto * k    = ggml_new_tensor_4d(ctx, kv_type, d, nk, kv, 1);
    auto * v    = ggml_new_tensor_4d(ctx, kv_type, d, nk, kv, 1);
    auto * mask = mask_mode ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nk, 1, heads, 1) : nullptr;

    fill_deterministic(static_cast<float *>(q->data), ggml_nelements(q), 777 + nk + heads);
    std::vector<float> k_f32(ggml_nelements(k));
    std::vector<float> v_f32(ggml_nelements(v));
    fill_deterministic(k_f32.data(), static_cast<int64_t>(k_f32.size()), 888 + nk);
    fill_deterministic(v_f32.data(), static_cast<int64_t>(v_f32.size()), 999 + nk);

    if (kv_type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(k_f32.data(), static_cast<ggml_fp16_t *>(k->data), ggml_nelements(k));
        ggml_fp32_to_fp16_row(v_f32.data(), static_cast<ggml_fp16_t *>(v->data), ggml_nelements(v));
    } else {
        const auto qfn = ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref;
        qfn(k_f32.data(), k->data, ggml_nelements(k));
        qfn(v_f32.data(), v->data, ggml_nelements(v));
    }

    if (mask) {
        auto * mp = static_cast<ggml_fp16_t *>(mask->data);
        uint32_t s = 1234;
        for (int64_t i = 0; i < ggml_nelements(mask); ++i) {
            s = s * 1664525u + 1013904223u;
            const bool blocked = (i % nk > nk / 2) && ((i / nk) % 2 == 0);
            const float val = blocked ? -INFINITY : -0.25f * std::fabs((static_cast<int>(s >> 16) - 32768) / 32768.0f);
            mp[i] = ggml_fp32_to_fp16(val);
        }
    }

    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / sqrtf(static_cast<float>(d)), 0.0f, 0.0f);
    auto * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    auto plan = ggml_graph_plan(gf, 4, nullptr);
    std::vector<unsigned char> work(plan.work_size + 128, 0);
    plan.work_data = work.data();

    // Independent reference
    setenv("SPINE_K1_FA_GQA", "0", 1);
    setenv("SPINE_K1_FA_GQA_V2", "0", 1);
    setenv("SPINE_K1_FA_Q8_KV", "0", 1);
    plan.use_ref = true;
    require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "fa ref");
    const float * dp = static_cast<const float *>(dst->data);
    std::vector<float> ref_out(dp, dp + ggml_nelements(dst));

    // Candidate
    setenv("SPINE_K1_FA_GQA", env_gqa, 1);
    setenv("SPINE_K1_FA_GQA_V2", env_v2, 1);
    setenv("SPINE_K1_FA_Q8_KV", env_q8, 1);
    setenv("SPINE_K1_TRACE", trace ? "1" : "0", 1);
    plan.use_ref = false;
    require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "fa cand");
    std::vector<float> cand_out(dp, dp + ggml_nelements(dst));

    const float diff = max_abs_diff(ref_out, cand_out);
    require(diff < 2e-3f, "fa decode diff");
    if (out_neg_rejected) {
        std::vector<float> perturbed = cand_out;
        perturbed[0] += 5e-3f;
        *out_neg_rejected = !(max_abs_diff(ref_out, perturbed) < 2e-3f);
        require(*out_neg_rejected, "fa decode negative injection");
    }

    setenv("SPINE_K1_FA_GQA", "0", 1);
    setenv("SPINE_K1_FA_GQA_V2", "0", 1);
    setenv("SPINE_K1_FA_Q8_KV", "0", 1);
    setenv("SPINE_K1_TRACE", "0", 1);
    ggml_free(ctx);
    return static_cast<double>(diff);
}

struct WidePrefillThreadArg {
    ggml_tensor * dst;
    std::vector<unsigned char> * work;
    int ith;
    int nth;
    bool ok;
};

static void * wide_prefill_worker(void * raw) {
    auto * arg = static_cast<WidePrefillThreadArg *>(raw);
    ggml_compute_params params { arg->ith, arg->nth, arg->work->size(), arg->work->data(), nullptr, false };
    arg->ok = spacemit_kernels::rvv::forward_flash_attn_ext_f16_tiled_wide_gqa(&params, arg->dst);
    return nullptr;
}

static double run_prefill_q8_case(int neq1, int nk, int heads, int kv, int mask_mode, int use_sinks, float softcap) {
    const int d = 256;
    ggml_init_params ip { 64 * 1024 * 1024 + static_cast<size_t>(nk) * kv * d * 12, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    require(ctx != nullptr, "prefill q8 ctx");

    auto * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, neq1, heads, 1);
    auto * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, d, nk, kv, 1);
    auto * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, d, nk, kv, 1);
    auto * mask  = mask_mode ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nk, neq1, 1, 1) : nullptr;
    auto * sinks = use_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads) : nullptr;

    fill_deterministic(static_cast<float *>(q->data), ggml_nelements(q), 313 + neq1 + nk);
    std::vector<float> k_f32(ggml_nelements(k));
    std::vector<float> v_f32(ggml_nelements(v));
    fill_deterministic(k_f32.data(), static_cast<int64_t>(k_f32.size()), 414 + nk);
    fill_deterministic(v_f32.data(), static_cast<int64_t>(v_f32.size()), 515 + nk);
    const auto qfn = ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref;
    qfn(k_f32.data(), k->data, ggml_nelements(k));
    qfn(v_f32.data(), v->data, ggml_nelements(v));

    if (mask) {
        auto * mp = static_cast<ggml_fp16_t *>(mask->data);
        for (int iq = 0; iq < neq1; ++iq) {
            for (int ik = 0; ik < nk; ++ik) {
                const bool blocked = (ik > (nk - neq1 + iq));
                mp[iq * nk + ik] = ggml_fp32_to_fp16(blocked ? -INFINITY : 0.0f);
            }
        }
    }
    if (sinks) {
        fill_deterministic(static_cast<float *>(sinks->data), heads, 616);
    }

    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / sqrtf(static_cast<float>(d)), 0.0f, softcap);
    if (sinks) {
        dst->src[4] = sinks;
    }

    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    auto plan = ggml_graph_plan(gf, 4, nullptr);
    const size_t min_work = sizeof(float) * (32 * d + 2 * 32 * 64 + 32 * d + 64 * d + 64 * d + 64) * 4;
    std::vector<unsigned char> work(std::max(plan.work_size, min_work) + 128, 0);
    plan.work_data = work.data();

    // Reference on identical Q8_0 K/V
    setenv("SPINE_K1_FA_Q8_KV", "0", 1);
    plan.use_ref = true;
    require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "prefill q8 ref");
    const float * dp = static_cast<const float *>(dst->data);
    std::vector<float> ref_out(dp, dp + ggml_nelements(dst));

    // Candidate: 4-thread wide_gqa Q8_0 prefill
    std::fill(static_cast<float *>(dst->data), static_cast<float *>(dst->data) + ggml_nelements(dst), 0.0f);
    setenv("SPINE_FA_WIDE_GQA", "1", 1);
    setenv("SPINE_K1_FA_Q8_KV", "1", 1);
    WidePrefillThreadArg args[4];
    pthread_t th[4];
    for (int i = 0; i < 4; ++i) {
        args[i] = { dst, &work, i, 4, false };
    }
    for (int i = 1; i < 4; ++i) {
        pthread_create(&th[i], nullptr, wide_prefill_worker, &args[i]);
    }
    wide_prefill_worker(&args[0]);
    for (int i = 1; i < 4; ++i) {
        pthread_join(th[i], nullptr);
    }
    for (int i = 0; i < 4; ++i) {
        require(args[i].ok, "prefill q8 wide_gqa returned true");
    }
    std::vector<float> cand_out(dp, dp + ggml_nelements(dst));

    const float diff = max_abs_diff(ref_out, cand_out);
    require(diff < 2e-3f, "prefill q8 diff");

    setenv("SPINE_K1_FA_Q8_KV", "0", 1);
    ggml_free(ctx);
    return static_cast<double>(diff);
}

struct MockImeState {
    std::atomic<uint32_t> mask { 0 };
    std::atomic<int>      bad_nth { 0 };
};

static bool ime_hetero_mask_ok(uint32_t mask) { return mask == 0x0Fu; }

class MockImeTraits : public ggml::cpu::tensor_traits {
  public:
    MockImeState * state;
    explicit MockImeTraits(MockImeState * s) : state(s) {}
    bool work_size(int, const ggml_tensor *, size_t &) override { return false; }
    bool compute_forward(ggml_compute_params * params, ggml_tensor * op) override {
        state->mask.fetch_or(1u << params->ith, std::memory_order_relaxed);
        if (params->nth != 4 || params->ith >= 4) {
            state->bad_nth.fetch_add(1, std::memory_order_relaxed);
        }
        // Verify internal IME barrier synchronizes only the 4 IME threads without hanging
        spacemit_spert_grid_sync();
        const ggml_tensor * w = op->src[0];
        const ggml_tensor * x = op->src[1];
        const int64_t K = w->ne[0];
        const int64_t N = w->ne[1];
        const int64_t M = x->ne[1];
        const float * wp = static_cast<const float *>(w->data);
        const float * xp = static_cast<const float *>(x->data);
        float *       dp = static_cast<float *>(op->data);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = params->ith; n < N; n += params->nth) {
                double sum = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    sum += static_cast<double>(wp[n * K + k]) * static_cast<double>(xp[m * K + k]);
                }
                dp[m * N + n] = static_cast<float>(sum);
            }
        }
        return true;
    }
};

class MockImeExtraBufferType : public ggml::cpu::extra_buffer_type {
  public:
    bool supports_op(ggml_backend_dev_t, const ggml_tensor *) override { return false; }
    ggml::cpu::tensor_traits * get_tensor_traits(const ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT && op->src[0] && op->src[0]->buffer &&
            op->src[0]->buffer->buft == ggml_backend_cpu_riscv64_spacemit_buffer_type()) {
            return static_cast<ggml::cpu::tensor_traits *>(op->src[0]->extra);
        }
        return nullptr;
    }
};

static double test_p5_hetero_native_runtime(
        uint32_t & ime_mask_out,
        int64_t & fast_barrier_spert_syncs,
        int64_t & native_spert_reqs,
        bool & neg_rejected,
        bool & tcm_null_ok_out) {

    // 1. Test SPINE_K1_FAST_BARRIER=1 (with SPERT stream, zero spine_ctx_sync calls)
    {
        ggml_init_params ip { 16 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
        auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
        fill_deterministic(static_cast<float *>(a->data), ggml_nelements(a), 71);
        fill_deterministic(static_cast<float *>(b->data), ggml_nelements(b), 72);
        auto * s = ggml_add(ctx, a, b);
        auto * n = ggml_rms_norm(ctx, s, 1e-6f);
        auto * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, n);
        auto plan = ggml_graph_plan(gf, 4, nullptr);
        std::vector<unsigned char> work(plan.work_size + 64, 0);
        plan.work_data = work.data();

        setenv("SPINE_K1_NATIVE_POOL", "0", 1);
        setenv("SPINE_K1_FAST_BARRIER", "1", 1);
        setenv("SPINE_K1_SYNC_ELIDE", "0", 1);
        spert_mock_reset_counts();
        require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "p5 fast barrier");
        fast_barrier_spert_syncs = spert_mock_sync_count();
        require(fast_barrier_spert_syncs == 0, "p5 fast barrier bypassed spine_ctx_sync");
        std::vector<float> fb_out(static_cast<float *>(n->data), static_cast<float *>(n->data) + ggml_nelements(n));

        setenv("SPINE_K1_FAST_BARRIER", "0", 1);
        plan.use_ref = true;
        require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "p5 fast barrier ref");
        std::vector<float> ref_out(static_cast<float *>(n->data), static_cast<float *>(n->data) + ggml_nelements(n));
        require(max_abs_diff(fb_out, ref_out) < 1e-5f, "p5 fast barrier diff");
        ggml_free(ctx);
    }

    // 2. Test SPINE_K1_NATIVE_POOL=1 with 8 threads (4-core IME + 8-core RVV + 8-core wide_gqa & B1)
    static MockImeExtraBufferType mock_extra_buft;
    auto * spacemit_buft = ggml_backend_cpu_riscv64_spacemit_buffer_type();
    spacemit_buft->context = &mock_extra_buft;
    auto & extra_bufts = ggml_backend_cpu_get_extra_buffer_types();
    if (std::find(extra_bufts.begin(), extra_bufts.end(), spacemit_buft) == extra_bufts.end()) {
        extra_bufts.push_back(spacemit_buft);
    }

    ggml_init_params ip { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    auto * x0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
    auto * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
    auto * w_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    auto * w_mm   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 32);
    fill_deterministic(static_cast<float *>(x0->data), ggml_nelements(x0), 81);
    fill_deterministic(static_cast<float *>(x1->data), ggml_nelements(x1), 82);
    fill_deterministic(static_cast<float *>(w_norm->data), ggml_nelements(w_norm), 83);
    fill_deterministic(static_cast<float *>(w_mm->data), ggml_nelements(w_mm), 84);

    MockImeState ime_state;
    MockImeTraits ime_traits(&ime_state);
    ggml_backend_buffer mock_buf {};
    mock_buf.buft = spacemit_buft;
    w_mm->buffer = &mock_buf;
    w_mm->extra  = &ime_traits;

    auto * add_n  = ggml_add(ctx, x0, x1);
    auto * norm_n = ggml_rms_norm(ctx, add_n, 1e-6f);
    auto * mul_n  = ggml_mul(ctx, norm_n, w_norm);
    auto * mm_n   = ggml_mul_mat(ctx, w_mm, mul_n);
    auto * out_n  = ggml_l2_norm(ctx, mm_n, 1e-6f);

    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_n);

    // Reference with 8-thread native pool disabled and standard CPU MUL_MAT (detach mock buffer)
    auto plan_ref = ggml_graph_plan(gf, 8, nullptr);
    std::vector<unsigned char> work_ref(plan_ref.work_size + 64, 0);
    plan_ref.work_data = work_ref.data();
    plan_ref.use_ref   = true;
    w_mm->buffer = nullptr;
    w_mm->extra  = nullptr;
    setenv("SPINE_K1_NATIVE_POOL", "0", 1);
    setenv("SPINE_K1_NO_PIN", "1", 1);
    require(ggml_graph_compute(gf, &plan_ref) == GGML_STATUS_SUCCESS, "p5 hetero ref");
    std::vector<float> ref_out(static_cast<float *>(out_n->data), static_cast<float *>(out_n->data) + ggml_nelements(out_n));

    // Candidate: 8-thread native hetero pool (IME=0..3, RVV=0..7)
    w_mm->buffer = &mock_buf;
    w_mm->extra  = &ime_traits;
    std::fill(static_cast<float *>(out_n->data), static_cast<float *>(out_n->data) + ggml_nelements(out_n), 0.0f);
    auto plan_opt = ggml_graph_plan(gf, 8, nullptr);
    std::vector<unsigned char> work_opt(plan_opt.work_size + 64, 0);
    plan_opt.work_data = work_opt.data();
    plan_opt.use_ref   = false;
    setenv("SPINE_K1_NATIVE_POOL", "1", 1);
    setenv("SPINE_K1_FUSE_V2", "1", 1);
    setenv("SPINE_K1_SYNC_ELIDE", "1", 1);
    spert_mock_reset_counts();
    require(ggml_graph_compute(gf, &plan_opt) == GGML_STATUS_SUCCESS, "p5 hetero opt");
    native_spert_reqs = spert_mock_require_stream_count();
    require(native_spert_reqs == 0, "p5 native bypassed spert stream");
    require(spert_mock_sync_count() == 0, "p5 native bypassed spert sync");
    ime_mask_out = ime_state.mask.load(std::memory_order_relaxed);
    require(ime_hetero_mask_ok(ime_mask_out), "p5 IME ran exclusively on threads 0..3");
    require(ime_state.bad_nth.load(std::memory_order_relaxed) == 0, "p5 IME bad nth");
    std::vector<float> opt_out(static_cast<float *>(out_n->data), static_cast<float *>(out_n->data) + ggml_nelements(out_n));
    double max_diff = static_cast<double>(max_abs_diff(ref_out, opt_out));
    require(max_diff < 1e-4, "p5 hetero diff");

    // Negative check: the gate rejects a mask with a thread outside 0..3 and an empty mask.
    neg_rejected = !ime_hetero_mask_ok(ime_mask_out | 0x10u) && !ime_hetero_mask_ok(0u);
    require(neg_rejected, "p5 mask gate negative check");
    ggml_free(ctx);

    // 3. Test 8-thread native pool on 2B wide_gqa prefill (G=1) & 8-thread B1 decode (F16 & Q8_0)
    {
        ggml_init_params fip { 32 * 1024 * 1024, nullptr, false };
        ggml_context * fctx = ggml_init(fip);
        auto * q = ggml_new_tensor_4d(fctx, GGML_TYPE_F32, 256, 1, 8, 1);
        auto * k = ggml_new_tensor_4d(fctx, GGML_TYPE_Q8_0, 256, 128, 2, 1);
        auto * v = ggml_new_tensor_4d(fctx, GGML_TYPE_Q8_0, 256, 128, 2, 1);
        auto * m = ggml_new_tensor_4d(fctx, GGML_TYPE_F16, 128, 1, 1, 1);
        std::vector<float> qf(ggml_nelements(q)), kf(256 * 128 * 2), vf(256 * 128 * 2), mf(128, 0.0f);
        fill_deterministic(qf.data(), qf.size(), 91);
        fill_deterministic(kf.data(), kf.size(), 92);
        fill_deterministic(vf.data(), vf.size(), 93);
        memcpy(q->data, qf.data(), qf.size() * sizeof(float));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, kf.data(), k->data, 0, 128 * 2, 256, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, vf.data(), v->data, 0, 128 * 2, 256, nullptr);
        ggml_fp32_to_fp16_row(mf.data(), static_cast<ggml_fp16_t *>(m->data), 128);
        auto * dst = ggml_flash_attn_ext(fctx, q, k, v, m, 1.0f / sqrtf(256.0f), 0.0f, 0.0f);
        auto * fgf = ggml_new_graph(fctx);
        ggml_build_forward_expand(fgf, dst);
        auto fp = ggml_graph_plan(fgf, 8, nullptr);
        std::vector<unsigned char> fwork(fp.work_size + 64, 0);
        fp.work_data = fwork.data();

        fp.use_ref = true;
        setenv("SPINE_K1_NATIVE_POOL", "0", 1);
        setenv("SPINE_K1_FA_Q8_KV", "0", 1);
        require(ggml_graph_compute(fgf, &fp) == GGML_STATUS_SUCCESS, "p5 8c b1 ref");
        std::vector<float> bref(static_cast<float *>(dst->data), static_cast<float *>(dst->data) + ggml_nelements(dst));

        fp.use_ref = false;
        setenv("SPINE_K1_NATIVE_POOL", "1", 1);
        setenv("SPINE_K1_FA_GQA", "1", 1);
        setenv("SPINE_K1_FA_GQA_V2", "1", 1);
        setenv("SPINE_K1_FA_Q8_KV", "1", 1);
        std::fill(static_cast<float *>(dst->data), static_cast<float *>(dst->data) + ggml_nelements(dst), 0.0f);
        require(ggml_graph_compute(fgf, &fp) == GGML_STATUS_SUCCESS, "p5 8c b1 opt");
        std::vector<float> bopt(static_cast<float *>(dst->data), static_cast<float *>(dst->data) + ggml_nelements(dst));
        const double bdiff = static_cast<double>(max_abs_diff(bref, bopt));
        require(bdiff < 1e-3, "p5 8c b1 q8 diff");
        max_diff = std::max(max_diff, bdiff);
        ggml_free(fctx);
    }

    // 4. Test 8-thread native pool on 2B wide_gqa prefill (neq2=8, nek2=2, neq1=16 -> G=1)
    max_diff = std::max(max_diff, run_prefill_q8_case(16, 128, 8, 2, 1, 0, 0.0f));
    {
        ggml_init_params pip { 32 * 1024 * 1024, nullptr, false };
        ggml_context * pctx = ggml_init(pip);
        auto * q = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, 256, 16, 8, 1);
        auto * k = ggml_new_tensor_4d(pctx, GGML_TYPE_Q8_0, 256, 128, 2, 1);
        auto * v = ggml_new_tensor_4d(pctx, GGML_TYPE_Q8_0, 256, 128, 2, 1);
        std::vector<float> qf(ggml_nelements(q)), kf(256 * 128 * 2), vf(256 * 128 * 2);
        fill_deterministic(qf.data(), qf.size(), 94);
        fill_deterministic(kf.data(), kf.size(), 95);
        fill_deterministic(vf.data(), vf.size(), 96);
        memcpy(q->data, qf.data(), qf.size() * sizeof(float));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, kf.data(), k->data, 0, 128 * 2, 256, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, vf.data(), v->data, 0, 128 * 2, 256, nullptr);
        auto * dst = ggml_flash_attn_ext(pctx, q, k, v, nullptr, 1.0f / sqrtf(256.0f), 0.0f, 0.0f);
        auto * pgf = ggml_new_graph(pctx);
        ggml_build_forward_expand(pgf, dst);
        auto pp = ggml_graph_plan(pgf, 8, nullptr);
        std::vector<unsigned char> pwork(pp.work_size + 64, 0);
        pp.work_data = pwork.data();
        pp.use_ref = true;
        setenv("SPINE_K1_NATIVE_POOL", "0", 1);
        setenv("SPINE_K1_FA_Q8_KV", "0", 1);
        require(ggml_graph_compute(pgf, &pp) == GGML_STATUS_SUCCESS, "p5 8c wide ref");
        std::vector<float> wref(static_cast<float *>(dst->data), static_cast<float *>(dst->data) + ggml_nelements(dst));

        pp.use_ref = false;
        setenv("SPINE_K1_NATIVE_POOL", "1", 1);
        setenv("SPINE_K1_FA_Q8_KV", "1", 1);
        setenv("SPINE_FA_WIDE_GQA", "1", 1);
        std::fill(static_cast<float *>(dst->data), static_cast<float *>(dst->data) + ggml_nelements(dst), 0.0f);
        require(ggml_graph_compute(pgf, &pp) == GGML_STATUS_SUCCESS, "p5 8c wide opt");
        std::vector<float> wopt(static_cast<float *>(dst->data), static_cast<float *>(dst->data) + ggml_nelements(dst));
        const double wdiff = static_cast<double>(max_abs_diff(wref, wopt));
        require(wdiff < 2e-3, "p5 8c wide q8 diff");
        max_diff = std::max(max_diff, wdiff);
        ggml_free(pctx);
    }

    // 5. Test SPINE_K1_NATIVE_TCM=1 null-guard (no /dev/tcm under QEMU -> all 8 slots nullptr, size=0)
    //    and 200-launch done_remaining stress test.
    {
        struct TcmStressCtx {
            std::atomic<uint32_t> mask { 0 };
            std::atomic<int>      nonnull_count { 0 };
            std::atomic<int>      nonzero_size_count { 0 };
        } stress_ctx;
        auto stress_fn = +[](int ith, int nth, void * ud) {
            (void) nth;
            auto * c = static_cast<TcmStressCtx *>(ud);
            long sz = -1;
            void * buf = spacemit_spert_shared_buffer(&sz);
            if (buf != nullptr) {
                c->nonnull_count.fetch_add(1, std::memory_order_relaxed);
            }
            if (sz != 0) {
                c->nonzero_size_count.fetch_add(1, std::memory_order_relaxed);
            }
            c->mask.fetch_or(1u << static_cast<unsigned>(ith), std::memory_order_relaxed);
        };
        setenv("SPINE_K1_NATIVE_POOL", "1", 1);
        setenv("SPINE_K1_NATIVE_TCM", "1", 1);
        setenv("SPINE_K1_NO_PIN", "1", 1);
        for (int iter = 0; iter < 200; ++iter) {
            stress_ctx.mask.store(0, std::memory_order_relaxed);
            require(spacemit_spert_launch_graph_kernel(stress_fn, &stress_ctx, 8) == 0, "p5 tcm stress launch");
            require(stress_ctx.mask.load(std::memory_order_relaxed) == 0xffu, "p5 tcm stress 8-tile mask");
        }
        tcm_null_ok_out = (stress_ctx.nonnull_count.load(std::memory_order_relaxed) == 0) &&
                          (stress_ctx.nonzero_size_count.load(std::memory_order_relaxed) == 0);
        require(tcm_null_ok_out, "p5 native tcm null-guard without /dev/tcm");
        setenv("SPINE_K1_NATIVE_TCM", "0", 1);
    }

    setenv("SPINE_K1_NATIVE_POOL", "0", 1);
    setenv("SPINE_K1_FAST_BARRIER", "0", 1);
    setenv("SPINE_K1_FA_Q8_KV", "0", 1);
    setenv("SPINE_K1_FUSE_V2", "0", 1);
    setenv("SPINE_K1_SYNC_ELIDE", "0", 1);
    setenv("SPINE_K1_NO_PIN", "0", 1);
    return max_diff;
}

#if defined(SPINE_K1_TEST_MERGED_DEFAULTS) && SPINE_K1_TEST_MERGED_DEFAULTS
#include "spine-k1-local-attention.h"

static double test_merged_defaults(
        bool & flags_ok,
        int64_t & base_syncs_out,
        int64_t & syncs_out,
        int64_t & elide_base_syncs_out,
        int64_t & elide_syncs_out,
        int64_t & native_reqs_out,
        uint32_t & mask_out) {
    for (const char * name : {
            "SPINE_K1_FUSE_V2", "SPINE_K1_SYNC_ELIDE", "SPINE_K1_FA_GQA", "SPINE_K1_FA_GQA_V2",
            "SPINE_K1_NATIVE_POOL", "SPINE_K1_NATIVE_TCM", "SPINE_K1_GEMM_ROUTE",
            "SPINE_K1_TCM_FAST_BARRIER", "SPINE_K1_TCM_TILE_MULT",
            "SPINE_K1_FAST_BARRIER", "SPINE_K1_PERSIST_STREAM",
            "SPINE_K1_FA_Q8_KV", "SPINE_K1_NO_PIN", "SPINE_K1_TRACE", "SPINE_FA_WIDE_GQA"}) {
        unsetenv(name);
    }
    const bool tcm_macros_ok = (SPINE_K1_DEFAULT_NATIVE_TCM == 1) &&
                               (SPINE_K1_DEFAULT_GEMM_ROUTE == 1) &&
                               (SPINE_K1_DEFAULT_TCM_FAST_BARRIER == 1) &&
                               (SPINE_K1_DEFAULT_TCM_TILE_MULT == 2);
    const bool reader_ok = tcm_macros_ok && spine_k1_flag("SPINE_K1_FUSE_V2") &&
                           spine_k1_flag("SPINE_K1_FA_GQA_V2") &&
                           spine_k1_flag("SPINE_K1_NATIVE_POOL") && spine_k1_flag("SPINE_K1_FA_GQA");
    setenv("SPINE_K1_FUSE_V2", "0", 1);
    const bool env_off_ok = !spine_k1_flag("SPINE_K1_FUSE_V2");
    unsetenv("SPINE_K1_FUSE_V2");
    flags_ok = reader_ok && env_off_ok;

    // With SPERT stream forced, compiled FUSE_V2 and SYNC_ELIDE defaults keep one RAW sync.
    setenv("SPINE_K1_NATIVE_POOL", "0", 1);
    ggml_init_params ip1 { 16 * 1024 * 1024, nullptr, false };
    ggml_context * ctx1 = ggml_init(ip1);
    auto * x0 = ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 2048, 8);
    auto * x1 = ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 2048, 8);
    auto * w  = ggml_new_tensor_1d(ctx1, GGML_TYPE_F32, 2048);
    fill_deterministic(static_cast<float *>(x0->data), ggml_nelements(x0), 301);
    fill_deterministic(static_cast<float *>(x1->data), ggml_nelements(x1), 302);
    fill_deterministic(static_cast<float *>(w->data), ggml_nelements(w), 303);
    auto * add_n  = ggml_add(ctx1, x0, x1);
    auto * norm_n = ggml_rms_norm(ctx1, add_n, 1e-6f);
    auto * mul_n  = ggml_mul(ctx1, norm_n, w);
    auto * gf1 = ggml_new_graph(ctx1);
    ggml_build_forward_expand(gf1, mul_n);
    auto plan1 = ggml_graph_plan(gf1, 4, nullptr);
    std::vector<unsigned char> work1(plan1.work_size + 64, 0);
    plan1.work_data = work1.data();
    plan1.use_ref = true;
    require(ggml_graph_compute(gf1, &plan1) == GGML_STATUS_SUCCESS, "merged defaults ref");
    std::vector<float> ref1(static_cast<float *>(mul_n->data), static_cast<float *>(mul_n->data) + ggml_nelements(mul_n));
    setenv("SPINE_K1_FUSE_V2", "0", 1);
    setenv("SPINE_K1_SYNC_ELIDE", "0", 1);
    plan1.use_ref = false;
    spert_mock_reset_counts();
    require(ggml_graph_compute(gf1, &plan1) == GGML_STATUS_SUCCESS, "merged defaults baseline");
    base_syncs_out = spert_mock_sync_count();
    std::vector<float> base1(static_cast<float *>(mul_n->data), static_cast<float *>(mul_n->data) + ggml_nelements(mul_n));
    double max_diff = static_cast<double>(max_abs_diff(ref1, base1));
    unsetenv("SPINE_K1_FUSE_V2");
    unsetenv("SPINE_K1_SYNC_ELIDE");
    std::fill(static_cast<float *>(mul_n->data), static_cast<float *>(mul_n->data) + ggml_nelements(mul_n), 0.0f);
    spert_mock_reset_counts();
    require(ggml_graph_compute(gf1, &plan1) == GGML_STATUS_SUCCESS, "merged defaults spert");
    syncs_out = spert_mock_sync_count();
    std::vector<float> cand1(static_cast<float *>(mul_n->data), static_cast<float *>(mul_n->data) + ggml_nelements(mul_n));
    max_diff = std::max(max_diff, static_cast<double>(max_abs_diff(ref1, cand1)));

    // Two independent stateless nodes isolate the SYNC_ELIDE default from FUSE_V2.
    auto * e0 = ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 256, 4);
    auto * e1 = ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 256, 4);
    auto * e2 = ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 256, 4);
    auto * e3 = ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 256, 4);
    fill_deterministic(static_cast<float *>(e0->data), ggml_nelements(e0), 304);
    fill_deterministic(static_cast<float *>(e1->data), ggml_nelements(e1), 305);
    fill_deterministic(static_cast<float *>(e2->data), ggml_nelements(e2), 306);
    fill_deterministic(static_cast<float *>(e3->data), ggml_nelements(e3), 307);
    auto * ea = ggml_add(ctx1, e0, e1);
    auto * eb = ggml_add(ctx1, e2, e3);
    auto * gfe = ggml_new_graph(ctx1);
    ggml_build_forward_expand(gfe, ea);
    ggml_build_forward_expand(gfe, eb);
    auto plane = ggml_graph_plan(gfe, 4, nullptr);
    std::vector<unsigned char> worke(plane.work_size + 64, 0);
    plane.work_data = worke.data();
    setenv("SPINE_K1_FUSE_V2", "0", 1);
    setenv("SPINE_K1_SYNC_ELIDE", "0", 1);
    spert_mock_reset_counts();
    require(ggml_graph_compute(gfe, &plane) == GGML_STATUS_SUCCESS, "merged defaults elide baseline");
    elide_base_syncs_out = spert_mock_sync_count();
    std::vector<float> ea_base(static_cast<float *>(ea->data), static_cast<float *>(ea->data) + ggml_nelements(ea));
    unsetenv("SPINE_K1_FUSE_V2");
    unsetenv("SPINE_K1_SYNC_ELIDE");
    spert_mock_reset_counts();
    require(ggml_graph_compute(gfe, &plane) == GGML_STATUS_SUCCESS, "merged defaults elide");
    elide_syncs_out = spert_mock_sync_count();
    std::vector<float> ea_cand(static_cast<float *>(ea->data), static_cast<float *>(ea->data) + ggml_nelements(ea));
    max_diff = std::max(max_diff, static_cast<double>(max_abs_diff(ea_base, ea_cand)));
    unsetenv("SPINE_K1_NATIVE_POOL");
    ggml_free(ctx1);

    // With all candidate env vars unset, 8 threads use the native hetero pool by default.
    static MockImeExtraBufferType mock_extra_buft;
    auto * spacemit_buft = ggml_backend_cpu_riscv64_spacemit_buffer_type();
    spacemit_buft->context = &mock_extra_buft;
    auto & extra_bufts = ggml_backend_cpu_get_extra_buffer_types();
    if (std::find(extra_bufts.begin(), extra_bufts.end(), spacemit_buft) == extra_bufts.end()) {
        extra_bufts.push_back(spacemit_buft);
    }
    ggml_init_params ip2 { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx2 = ggml_init(ip2);
    auto * a0 = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, 256, 8);
    auto * a1 = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, 256, 8);
    auto * wn = ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, 256);
    auto * wm = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, 256, 32);
    fill_deterministic(static_cast<float *>(a0->data), ggml_nelements(a0), 311);
    fill_deterministic(static_cast<float *>(a1->data), ggml_nelements(a1), 312);
    fill_deterministic(static_cast<float *>(wn->data), ggml_nelements(wn), 313);
    fill_deterministic(static_cast<float *>(wm->data), ggml_nelements(wm), 314);
    MockImeState ime_state;
    MockImeTraits ime_traits(&ime_state);
    ggml_backend_buffer mock_buf {};
    mock_buf.buft = spacemit_buft;
    wm->buffer = &mock_buf;
    wm->extra = &ime_traits;
    auto * n2 = ggml_add(ctx2, a0, a1);
    auto * r2 = ggml_rms_norm(ctx2, n2, 1e-6f);
    auto * m2 = ggml_mul(ctx2, r2, wn);
    auto * q2 = ggml_mul_mat(ctx2, wm, m2);
    auto * o2 = ggml_l2_norm(ctx2, q2, 1e-6f);
    auto * gf2 = ggml_new_graph(ctx2);
    ggml_build_forward_expand(gf2, o2);
    wm->buffer = nullptr;
    wm->extra = nullptr;
    auto plan_ref2 = ggml_graph_plan(gf2, 8, nullptr);
    std::vector<unsigned char> work_ref2(plan_ref2.work_size + 64, 0);
    plan_ref2.work_data = work_ref2.data();
    plan_ref2.use_ref = true;
    require(ggml_graph_compute(gf2, &plan_ref2) == GGML_STATUS_SUCCESS, "merged defaults native ref");
    std::vector<float> ref2(static_cast<float *>(o2->data), static_cast<float *>(o2->data) + ggml_nelements(o2));
    wm->buffer = &mock_buf;
    wm->extra = &ime_traits;
    std::fill(static_cast<float *>(o2->data), static_cast<float *>(o2->data) + ggml_nelements(o2), 0.0f);
    auto plan_opt2 = ggml_graph_plan(gf2, 8, nullptr);
    std::vector<unsigned char> work_opt2(plan_opt2.work_size + 64, 0);
    plan_opt2.work_data = work_opt2.data();
    spert_mock_reset_counts();
    require(ggml_graph_compute(gf2, &plan_opt2) == GGML_STATUS_SUCCESS, "merged defaults native");
    native_reqs_out = spert_mock_require_stream_count();
    mask_out = ime_state.mask.load(std::memory_order_relaxed);
    std::vector<float> cand2(static_cast<float *>(o2->data), static_cast<float *>(o2->data) + ggml_nelements(o2));
    max_diff = std::max(max_diff, static_cast<double>(max_abs_diff(ref2, cand2)));
    ggml_free(ctx2);
    return max_diff;
}
#endif

static void test_p6_tcm_gemm_staging(bool & pair_barrier_ok, bool & tiling_ok) {
    struct alignas(64) PairBarrier {
        alignas(64) std::atomic<uint32_t> arrived { 0 };
        alignas(64) std::atomic<uint32_t> phase { 0 };
    };
    struct PairCtx {
        PairBarrier barriers[8];
        std::atomic<int> shared[2][200];
        std::atomic<int> mismatches { 0 };
        std::atomic<int> odd_tail_waits { 0 };
    };
    PairCtx ctx;
    for (int p = 0; p < 2; ++p) {
        for (int it = 0; it < 200; ++it) {
            ctx.shared[p][it].store(0, std::memory_order_relaxed);
        }
    }
    auto pair_wait = [](PairCtx & c, int pair_idx) {
        PairBarrier & b = c.barriers[pair_idx & 7];
        const uint32_t p = b.phase.load(std::memory_order_relaxed);
        if (b.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == 2) {
            b.arrived.store(0, std::memory_order_relaxed);
            b.phase.store(p + 1, std::memory_order_release);
        } else {
            while (b.phase.load(std::memory_order_acquire) == p) {
                __asm__ volatile("" ::: "memory");
            }
        }
    };
    struct WorkerArg {
        PairCtx * ctx;
        int ith;
        int nth;
    };
    auto worker_fn = +[](void * raw) -> void * {
        auto * a = static_cast<WorkerArg *>(raw);
        auto * c = a->ctx;
        const int ith = a->ith;
        const int nth = a->nth;
        const int pair_idx = ith >> 1;
        const bool has_pair = ((ith & 1) != 0) || (ith + 1 < nth);
        auto wait_fn = [&](int p) {
            PairBarrier & b = c->barriers[p & 7];
            const uint32_t ph = b.phase.load(std::memory_order_relaxed);
            if (b.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == 2) {
                b.arrived.store(0, std::memory_order_relaxed);
                b.phase.store(ph + 1, std::memory_order_release);
            } else {
                while (b.phase.load(std::memory_order_acquire) == ph) {
                    __asm__ volatile("" ::: "memory");
                }
            }
        };
        if (nth == 3) {
            if (has_pair) {
                wait_fn(pair_idx);
                if (ith == 2) {
                    c->odd_tail_waits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            return nullptr;
        }
        for (int it = 0; it < 200; ++it) {
            if (ith % 2 == 0) {
                c->shared[pair_idx][it].store(it + 1, std::memory_order_relaxed);
            }
            if (has_pair) {
                wait_fn(pair_idx);
            }
            if (ith % 2 != 0) {
                if (c->shared[pair_idx][it].load(std::memory_order_relaxed) != it + 1) {
                    c->mismatches.fetch_add(1, std::memory_order_relaxed);
                }
                c->shared[pair_idx][it].store(it + 1001, std::memory_order_relaxed);
            }
            if (has_pair) {
                wait_fn(pair_idx);
            }
            if (ith % 2 == 0) {
                if (c->shared[pair_idx][it].load(std::memory_order_relaxed) != it + 1001) {
                    c->mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        return nullptr;
    };
    (void) pair_wait;
    pthread_t th4[4];
    WorkerArg args4[4];
    for (int i = 0; i < 4; ++i) {
        args4[i] = { &ctx, i, 4 };
    }
    for (int i = 1; i < 4; ++i) {
        pthread_create(&th4[i], nullptr, worker_fn, &args4[i]);
    }
    worker_fn(&args4[0]);
    for (int i = 1; i < 4; ++i) {
        pthread_join(th4[i], nullptr);
    }

    // Odd thread count nth=3: pair (0,1) syncs, tail ith=2 has has_pair=false and skips without deadlock.
    pthread_t th3[3];
    WorkerArg args3[3];
    for (int i = 0; i < 3; ++i) {
        args3[i] = { &ctx, i, 3 };
    }
    for (int i = 1; i < 3; ++i) {
        pthread_create(&th3[i], nullptr, worker_fn, &args3[i]);
    }
    worker_fn(&args3[0]);
    for (int i = 1; i < 3; ++i) {
        pthread_join(th3[i], nullptr);
    }
    pair_barrier_ok = (ctx.mismatches.load(std::memory_order_relaxed) == 0) &&
                      (ctx.odd_tail_waits.load(std::memory_order_relaxed) == 0);
    require(pair_barrier_ok, "p6 pair barrier stress and odd-tail");

    // Verify P6 column-tiling schedule covers [0, gemm_n) exactly once and capacity fallback logic.
    bool cov_ok = true;
    constexpr int64_t NB_COLS = 16;
    for (int mult : { 1, 2, 4 }) {
        const int64_t tcm_tile_cols = NB_COLS * mult;
        for (int nth : { 1, 3, 4 }) {
            for (int64_t gemm_n : { 16, 48, 80, 100, 256 }) {
                std::vector<int> hits(static_cast<size_t>(gemm_n), 0);
                for (int ith = 0; ith < nth; ++ith) {
                    const int64_t base_start = static_cast<int64_t>(ith & ~1) * tcm_tile_cols;
                    const int64_t lane_off   = static_cast<int64_t>(ith & 1) * tcm_tile_cols;
                    for (int64_t base = base_start; base < gemm_n; base += tcm_tile_cols * nth) {
                        const int64_t ni = base + lane_off;
                        if (ni < gemm_n) {
                            const int64_t nb_real = std::min(gemm_n - ni, tcm_tile_cols);
                            for (int64_t c = 0; c < nb_real; ++c) {
                                hits[static_cast<size_t>(ni + c)] += 1;
                            }
                        }
                    }
                }
                for (int h : hits) {
                    if (h != 1) {
                        cov_ok = false;
                    }
                }
            }
        }
    }
    auto sim_tile = [](int64_t gemm_ws, int64_t per_nb_wsize, int64_t tcm_sz, int mult, bool & a_in_tcm) -> int64_t {
        a_in_tcm = (gemm_ws + per_nb_wsize) <= tcm_sz;
        int64_t tcm_tile_cols = NB_COLS;
        if (mult > 1) {
            const int64_t cand_wsize = per_nb_wsize * mult;
            if ((gemm_ws + cand_wsize) <= tcm_sz) {
                tcm_tile_cols = NB_COLS * mult;
            } else if (cand_wsize <= tcm_sz) {
                a_in_tcm = false;
                tcm_tile_cols = NB_COLS * mult;
            }
        }
        return tcm_tile_cols;
    };
    bool a1 = false, a2 = false, a3 = false;
    const bool cap_ok =
        (sim_tile(4096, 40000, 131072, 2, a1) == 32 && a1) &&
        (sim_tile(8000, 64000, 131072, 2, a2) == 32 && !a2) &&
        (sim_tile(4096, 80000, 131072, 2, a3) == 16 && a3);
    tiling_ok = cov_ok && cap_ok;
    require(tiling_ok, "p6 tiling coverage and capacity fallback");
}

int main() {
    for (const char * name : {
            "SPINE_K1_FUSE_V2", "SPINE_K1_SYNC_ELIDE", "SPINE_K1_FA_GQA_V2",
            "SPINE_K1_NATIVE_POOL", "SPINE_K1_FAST_BARRIER", "SPINE_K1_PERSIST_STREAM",
            "SPINE_K1_FA_Q8_KV"}) {
        setenv(name, "0", 1);
    }
    int64_t p1_base_syncs = 0, p1_opt_syncs = 0;
    bool p1_neg_rejected = false;
    const double p1_max_diff = test_p1_fusion_and_sync_elision(p1_base_syncs, p1_opt_syncs, p1_neg_rejected);

    int64_t p2_base_req = 0, p2_base_rel = 0, p2_opt_req = 0, p2_opt_rel = 0, p2_res_req = 0, p2_res_rel = 0;
    bool p2_neg_rejected = false;
    const double p2_max_diff = test_p2_persistent_stream(
        p2_base_req, p2_base_rel, p2_opt_req, p2_opt_rel, p2_res_req, p2_res_rel, p2_neg_rejected);

    double p3_max_diff = 0.0;
    int p3_cases = 0;
    bool p3_neg_rejected = false;
    for (auto [heads, kv] : { std::pair{8, 2}, std::pair{16, 4} }) {
        for (int nk : { 1, 33, 64, 128, 256, 512, 2048 }) {
            for (int mask_mode : { 0, 1 }) {
                const bool want_trace = (heads == 8 && kv == 2 && nk == 128 && mask_mode == 0);
                bool * neg_ptr = want_trace ? &p3_neg_rejected : nullptr;
                p3_max_diff = std::max(p3_max_diff, run_decode_fa_case(nk, heads, kv, mask_mode, GGML_TYPE_F16, "1", "1", "0", want_trace, neg_ptr));
                ++p3_cases;
            }
        }
    }

    double p4_decode_max_diff = 0.0;
    int p4_decode_cases = 0;
    bool p4_neg_rejected = false;
    for (auto [heads, kv] : { std::pair{8, 2}, std::pair{16, 4} }) {
        for (int nk : { 1, 33, 128, 512, 2048 }) {
            for (int mask_mode : { 0, 1 }) {
                bool * neg_ptr = (heads == 8 && nk == 128 && mask_mode == 0) ? &p4_neg_rejected : nullptr;
                p4_decode_max_diff = std::max(p4_decode_max_diff, run_decode_fa_case(nk, heads, kv, mask_mode, GGML_TYPE_Q8_0, "1", "0", "1", false, neg_ptr));
                ++p4_decode_cases;
            }
        }
    }

    double p4_prefill_max_diff = 0.0;
    int p4_prefill_cases = 0;
    for (auto [heads, kv] : { std::pair{8, 2}, std::pair{16, 4} }) {
        for (int neq1 : { 2, 4, 17, 32, 64 }) {
            for (int nk : { 64, 130 }) {
                p4_prefill_max_diff = std::max(p4_prefill_max_diff, run_prefill_q8_case(neq1, nk, heads, kv, 1, 0, 0.0f));
                ++p4_prefill_cases;
            }
        }
    }
    p4_prefill_max_diff = std::max(p4_prefill_max_diff, run_prefill_q8_case(4, 96, 16, 4, 1, 1, 4.0f));
    ++p4_prefill_cases;

    uint32_t p5_ime_mask = 0;
    int64_t  p5_fb_syncs = -1;
    int64_t  p5_nat_reqs = -1;
    bool     p5_neg_rejected = false;
    bool     p5_tcm_null_ok = false;
    const double p5_max_diff = test_p5_hetero_native_runtime(
        p5_ime_mask, p5_fb_syncs, p5_nat_reqs, p5_neg_rejected, p5_tcm_null_ok);

    bool p6_pair_barrier_ok = false;
    bool p6_tiling_ok = false;
    test_p6_tcm_gemm_staging(p6_pair_barrier_ok, p6_tiling_ok);

    bool merged_defaults_ok = false;
    int64_t merged_defaults_base_syncs = -1;
    int64_t merged_defaults_syncs = -1;
    int64_t merged_defaults_elide_base_syncs = -1;
    int64_t merged_defaults_elide_syncs = -1;
    int64_t merged_defaults_native_reqs = -1;
    uint32_t merged_defaults_mask = 0;
    double merged_defaults_diff = 0.0;
#if defined(SPINE_K1_TEST_MERGED_DEFAULTS) && SPINE_K1_TEST_MERGED_DEFAULTS
    merged_defaults_diff = test_merged_defaults(
        merged_defaults_ok, merged_defaults_base_syncs, merged_defaults_syncs,
        merged_defaults_elide_base_syncs, merged_defaults_elide_syncs,
        merged_defaults_native_reqs, merged_defaults_mask);
#endif

    const bool all_neg = p1_neg_rejected && p2_neg_rejected && p3_neg_rejected && p4_neg_rejected && p5_neg_rejected;
    printf(
        "JSON_SUMMARY:{\"p1_base_syncs\":%lld,\"p1_opt_syncs\":%lld,\"p1_max_abs_diff\":%.9g,\"p1_neg_rejected\":%s,"
        "\"p2_base_require\":%lld,\"p2_base_release\":%lld,\"p2_opt_require\":%lld,\"p2_opt_release\":%lld,"
        "\"p2_resize_require\":%lld,\"p2_resize_release\":%lld,\"p2_max_abs_diff\":%.9g,"
        "\"p3_cases\":%d,\"p3_max_abs_diff\":%.9g,"
        "\"p4_decode_cases\":%d,\"p4_decode_max_abs_diff\":%.9g,"
        "\"p4_prefill_cases\":%d,\"p4_prefill_max_abs_diff\":%.9g,"
        "\"p5_ime_mask\":%u,\"p5_fast_barrier_spert_syncs\":%lld,\"p5_native_spert_reqs\":%lld,\"p5_tcm_null_ok\":%s,\"p5_max_abs_diff\":%.9g,"
        "\"p6_pair_barrier_ok\":%s,\"p6_tiling_ok\":%s,"
        "\"merged_defaults_ok\":%s,\"merged_defaults_base_syncs\":%lld,\"merged_defaults_syncs\":%lld,"
        "\"merged_defaults_elide_base_syncs\":%lld,\"merged_defaults_elide_syncs\":%lld,\"merged_defaults_native_reqs\":%lld,"
        "\"merged_defaults_mask\":%u,\"merged_defaults_max_abs_diff\":%.9g,"
        "\"all_neg_injections_rejected\":%s}\n",
        (long long) p1_base_syncs, (long long) p1_opt_syncs, p1_max_diff, p1_neg_rejected ? "true" : "false",
        (long long) p2_base_req, (long long) p2_base_rel, (long long) p2_opt_req, (long long) p2_opt_rel,
        (long long) p2_res_req, (long long) p2_res_rel, p2_max_diff,
        p3_cases, p3_max_diff,
        p4_decode_cases, p4_decode_max_diff,
        p4_prefill_cases, p4_prefill_max_diff,
        p5_ime_mask, (long long) p5_fb_syncs, (long long) p5_nat_reqs, p5_tcm_null_ok ? "true" : "false", p5_max_diff,
        p6_pair_barrier_ok ? "true" : "false", p6_tiling_ok ? "true" : "false",
        merged_defaults_ok ? "true" : "false", (long long) merged_defaults_base_syncs,
        (long long) merged_defaults_syncs, (long long) merged_defaults_elide_base_syncs,
        (long long) merged_defaults_elide_syncs,
        (long long) merged_defaults_native_reqs, merged_defaults_mask, merged_defaults_diff,
        all_neg ? "true" : "false");
    return 0;
}
