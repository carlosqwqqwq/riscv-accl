#include "ggml.h"
#include "gguf.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "traits.h"
#include "spacemit/ime.h"
#include "spacemit/spine_tcm.h"
#include "spacemit/ime_kernels.h"
#include "spacemit/spacemit_spert_adapter.h"
#include <riscv_vector.h>
#include <sched.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int cores = 4;
constexpr int width = 64;
constexpr int block = 32;
constexpr int half = block / 2;
constexpr int calls = 96;
constexpr int shapes[][2] = {{2048,6144}, {2560,9216}, {6144,2048}, {9216,2560}};
struct W { _Float16 scale; unsigned char q[half]; };
struct alignas(64) Tile { _Float16 scale[width]; int8_t q[half][width]; };
struct A { float scale; int8_t q[block]; };
static_assert(sizeof(W) == 18 && sizeof(A) == 36 && sizeof(Tile) == width * sizeof(W));

void require(bool ok, const char *msg) {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::fflush(stderr); std::_Exit(1); }
}

struct Job {
    int k, n, first;
    int iterations = 1;
    ggml_tensor *op = nullptr;
    std::vector<Tile> tiles;
    std::vector<unsigned char> scratch;
    std::vector<float> output;
    std::vector<A> a[cores];
    void *tcm[cores]{};
    size_t sizes[cores]{};

    void vector_part(int rank, float *result) {
        const int blocks = k / block;
        const auto *x = static_cast<const float *>(op->src[1]->data);
        auto *local = a[rank].data();
        spacemit_kernels::ime1::quantize_a_row_i8(block, x, k, reinterpret_cast<uint8_t *>(local));
        const int count = (n - first) / (width * cores);
        for (int i = rank * count; i < (rank + 1) * count; ++i) {
            auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
            for (int b = 0; b < blocks; ++b) {
                const Tile &w = tiles[i * blocks + b];
                auto dot = __riscv_vmv_v_x_i16m4(0, width);
                for (int j = 0; j < half; ++j) {
                    const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                    const auto lo = __riscv_vsra_vx_i8m2(__riscv_vsll_vx_i8m2(pair, 4, width), 4, width);
                    const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                    dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                    dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
                }
                auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
                y = __riscv_vfmacc_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(dot, width), scale, width);
            }
            __riscv_vse32_v_f32m8(result + first + i*width, y, width);
        }
    }
};

void run(int id, int, void *ptr) {
    auto &p = *static_cast<Job *>(ptr);
    cpu_set_t mask;
    require(sched_getaffinity(0, sizeof(mask), &mask) == 0 && CPU_COUNT(&mask) == 1 &&
            CPU_ISSET(id, &mask), "Unexpected CPU affinity");
    if (id < cores) {
        long bytes = 0;
        auto *ptr_tcm = spacemit_spert_shared_buffer(&bytes);
        require(ptr_tcm && bytes >= long(16 * (p.k / block) * sizeof(W)), "TCM block too small");
        if (p.iterations == 1) {
            const auto address = reinterpret_cast<uintptr_t>(ptr_tcm);
            std::ifstream maps("/proc/self/maps");
            std::string line;
            while (std::getline(maps, line)) {
                unsigned long begin, end;
                char perms[5], path[32];
                if (std::sscanf(line.c_str(), "%lx-%lx %4s %*s %*s %*s %31s", &begin, &end, perms, path) == 4 &&
                    std::strcmp(path, "/dev/tcm") == 0 && std::strncmp(perms, "rw", 2) == 0 &&
                    address >= begin && address < end && end - address >= size_t(bytes)) {
                    p.tcm[id] = ptr_tcm;
                    p.sizes[id] = size_t(bytes);
                    break;
                }
            }
            require(p.tcm[id], "TCM block has no device mapping");
        } else {
            require(p.tcm[id] == ptr_tcm && p.sizes[id] == size_t(bytes), "TCM block changed");
        }
    }
    if (p.iterations == 1) {
        spacemit_spert_grid_sync();
        if (id == 0) {
            for (int i = 0; i < cores; ++i) {
                auto a = reinterpret_cast<uintptr_t>(p.tcm[i]);
                for (int j = 0; j < i; ++j) {
                    auto b = reinterpret_cast<uintptr_t>(p.tcm[j]);
                    require(a + p.sizes[i] <= b || b + p.sizes[j] <= a, "TCM blocks overlap");
                }
            }
        }
        spacemit_spert_grid_sync();
    }
    ggml_compute_params args{id, cores, p.scratch.size(), p.scratch.data(), nullptr, false};
    ggml_tensor op = *p.op;
    for (int i = 0; i < p.iterations; ++i) {
        float *result = p.output.data() + i * p.n;
        op.data = result;
        if (id < cores) {
            spacemit_spert_set_active_group(1);
            require(ggml_cpu_extra_compute_forward(&args, &op), "IME dispatch failed");
            spacemit_spert_set_active_group(0);
        } else if (p.first < p.n) {
            p.vector_part(id - cores, result);
        }
        spacemit_spert_grid_sync();
    }
}
}

int main(int argc, char **argv) {
    require(argc == 4 && std::strlen(argv[1]) == 1 && std::strlen(argv[2]) == 1, "Give the shape index, share in eighths, and GGUF path. The RVV share rounds down to a whole group of tiles.");
    const unsigned shape = argv[1][0]-'0', share = argv[2][0]-'0';
    require(shape < std::size(shapes) && share <= 6, "Invalid shape or share");
    const auto [k,n] = shapes[shape];
    const int blocks = k / block;
    const int tail = (n * share / (8 * cores * width)) * cores * width;
    Job job{};
    job.k = k; job.n = n; job.first = n - tail;
    require(__riscv_vsetvlmax_e8m2() == width && spacemit_spert_native_pool_enabled(), "Use the K1 native pool");
    const char *route = std::getenv("SPINE_K1_GEMM_ROUTE");
    require(route && std::strcmp(route, "1") == 0, "Set SPINE_K1_GEMM_ROUTE to 1");
    ggml_cpu_init();
    spine_tcm_mem_info_t layout{};
    require(spine_tcm_runtime_layout_info(&layout) == 0 && !layout.is_fake_tcm, "No physical TCM");
    auto *ctx = ggml_init({1024*1024, nullptr, true});
    require(ctx, "No weight context");
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, job.first);
    auto *buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_riscv64_spacemit_buffer_type());
    require(buf && w->extra, "No IME tensor");
    auto *act = ggml_init({2*1024*1024, nullptr, false});
    require(act, "No input context");
    auto *x = ggml_new_tensor_2d(act, GGML_TYPE_F32, k, 1);
    auto *input = static_cast<float *>(x->data);
    job.op = ggml_mul_mat(act, w, x);
    job.output.resize(n * calls);
    size_t bytes = 0;
    require(ggml_cpu_extra_work_size(cores, job.op, &bytes), "No IME workspace");
    job.scratch.resize(bytes);
    for (auto &a : job.a) a.resize(blocks);
    uint32_t state = 42;
    auto next = [&]() { state = state * 1664525u + 1013904223u; return state >> 16; };
    for (int b = 0; b < blocks; ++b) {
        float scale = (1 + b % 4) / 128.f;
        for (int j = 0; j < block; ++j)
            input[b*block+j] = (j == 0 ? 127 : int(next()%255)-127) * scale;
    }
    const char *name = k < n ? "blk.0.ffn_up.weight" : "blk.0.ffn_down.weight";
    FILE *file = std::fopen(argv[3], "rb");
    require(file, "Cannot open the GGUF file");
    ggml_context *meta = nullptr;
    auto *model = gguf_init_from_file_ptr(file, {true, &meta});
    require(model && meta, "Cannot read the GGUF header");
    const auto id = gguf_find_tensor(model, name);
    auto *tensor = ggml_get_tensor(meta, name);
    require(id >= 0 && tensor && tensor->type == GGML_TYPE_Q4_0 && ggml_n_dims(tensor) == 2 &&
            tensor->ne[0] == k && tensor->ne[1] == n, "Incorrect weight shape or type");
    const auto offset = gguf_get_data_offset(model) + gguf_get_tensor_offset(model, id);
    std::vector<W> raw(n * blocks);
    require(std::fseek(file, offset, SEEK_SET) == 0 &&
            std::fread(raw.data(), sizeof(W), raw.size(), file) == raw.size(), "Cannot read the weights");
    std::fclose(file);
    gguf_free(model);
    ggml_free(meta);
    job.tiles.resize((tail/width)*blocks);
    std::vector<float> ref(n);
    for (int col = 0; col < n; ++col) {
        float value = 0;
        for (int b = 0; b < blocks; ++b) {
            const W &item = raw[col*blocks+b];
            float subtotal = 0;
            for (int j = 0; j < half; ++j) {
                const int low = (item.q[j] & 15) - 8, high = (item.q[j] >> 4) - 8;
                subtotal += input[b*block+j] * low + input[b*block+j+half] * high;
            }
            value = std::fma(float(item.scale), subtotal, value);
            if (col >= job.first) {
                const int idx = col - job.first;
                auto &tile = job.tiles[(idx/width)*blocks+b];
                tile.scale[idx%width] = item.scale;
                for (int j = 0; j < half; ++j) tile.q[j][idx%width] = int8_t(item.q[j] ^ 0x88);
            }
        }
        ref[col] = value;
    }
    ggml_backend_tensor_set(w, raw.data(), 0, ggml_nbytes(w));
    for (int reps : {1, calls}) {
        job.iterations = reps;
        std::fill(job.output.begin(), job.output.end(), NAN);
        const auto start = std::chrono::steady_clock::now();
        require(spacemit_spert_launch_graph_kernel(run, &job, cores*2) == 0, "Launch failed");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        for (int i = 0; i < reps * n; ++i) {
            if (!std::isfinite(job.output[i]) || job.output[i] != ref[i % n]) {
                std::fprintf(stderr, "Call %d column %d produced %.9g. Expected %.9g.\n", i/n, i%n, job.output[i], ref[i%n]);
                return 1;
            }
        }
        require(std::printf("K=%d N=%d rvv=%d calls=%d ms_per_call=%.8f checked=%d\n",
                            k, n, tail, reps, ms/reps, n*reps) > 0 && std::fflush(stdout) == 0,
                "Cannot write the result");
    }
    ggml_free(act);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
