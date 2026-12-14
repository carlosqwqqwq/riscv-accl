#include "spert_mock.h"
#include "ggml-backend-impl.h"
#include "ime_env.h"

#include <atomic>
#include <cstdlib>
#include <pthread.h>
#include <vector>

namespace ggml::cpu::riscv64_spacemit {
spine_env_info::spine_env_info() {
    perfer_core_ids  = { 0, 1, 2, 3 };
    num_perfer_cores = 4;
    num_cores        = 8;
}
spine_env_info::~spine_env_info() = default;
spine_env_info global_spine_env_info;
}  // namespace ggml::cpu::riscv64_spacemit

namespace {

struct MockStream {
    int n_tiles = 0;
};

struct MockTileCtx {
    int               ith     = 0;
    pthread_barrier_t * barrier = nullptr;
    void *            shared  = nullptr;
    size_t            size    = 0;
};

struct WorkerArg {
    void (*fn)(int64_t, void *);
    void *      user_data;
    MockTileCtx ctx;
};

thread_local MockTileCtx * tls_tile = nullptr;

std::atomic<int64_t> g_sync_count { 0 };
std::atomic<int64_t> g_require_count { 0 };
std::atomic<int64_t> g_release_count { 0 };

void * mock_worker_entry(void * raw) {
    auto * arg = static_cast<WorkerArg *>(raw);
    tls_tile   = &arg->ctx;
    arg->fn(reinterpret_cast<int64_t>(&arg->ctx), arg->user_data);
    tls_tile = nullptr;
    return nullptr;
}

}  // namespace

namespace spert::detail {
SharedBufferView ctx_shared_buffer() {
    if (!tls_tile) {
        return { nullptr, 0 };
    }
    return { tls_tile->shared, tls_tile->size };
}
}  // namespace spert::detail

extern "C" {

int ggml_backend_cpu_riscv64_spacemit_num_prefer_cores(void) {
    return ggml::cpu::riscv64_spacemit::global_spine_env_info.num_perfer_cores;
}

struct ggml_backend_buffer_type * ggml_backend_cpu_riscv64_spacemit_buffer_type(void) {
    static ggml_backend_buffer_type mock_buft = {
        { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr },
        nullptr,
        nullptr,
    };
    return &mock_buft;
}

int64_t spine_require_stream_with_config(int n_tiles, const int64_t * /*core_ids*/) {
    g_require_count.fetch_add(1, std::memory_order_relaxed);
    auto * s   = new MockStream();
    s->n_tiles = n_tiles;
    return reinterpret_cast<int64_t>(s);
}

void spine_parallel_dispatch_1d(int64_t stream, void * fn_ptr, void * user_data, int n_tiles) {
    auto * s = reinterpret_cast<MockStream *>(stream);
    if (!s) {
        return;
    }
    auto fn = reinterpret_cast<void (*)(int64_t, void *)>(fn_ptr);
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, nullptr, static_cast<unsigned>(n_tiles));

    constexpr size_t kSharedBytes = 128 * 1024;
    std::vector<void *> buffers(static_cast<size_t>(n_tiles), nullptr);
    for (int i = 0; i < n_tiles; ++i) {
        void * ptr = nullptr;
        if (posix_memalign(&ptr, 64, kSharedBytes) == 0) {
            buffers[static_cast<size_t>(i)] = ptr;
        }
    }

    std::vector<WorkerArg> args(static_cast<size_t>(n_tiles));
    for (int i = 0; i < n_tiles; ++i) {
        args[static_cast<size_t>(i)].fn         = fn;
        args[static_cast<size_t>(i)].user_data  = user_data;
        args[static_cast<size_t>(i)].ctx.ith    = i;
        args[static_cast<size_t>(i)].ctx.barrier = &barrier;
        args[static_cast<size_t>(i)].ctx.shared = buffers[static_cast<size_t>(i)];
        args[static_cast<size_t>(i)].ctx.size   = kSharedBytes;
    }

    std::vector<pthread_t> threads(static_cast<size_t>(n_tiles));
    for (int i = 1; i < n_tiles; ++i) {
        pthread_create(&threads[static_cast<size_t>(i)], nullptr, mock_worker_entry,
                       &args[static_cast<size_t>(i)]);
    }
    mock_worker_entry(&args[0]);
    for (int i = 1; i < n_tiles; ++i) {
        pthread_join(threads[static_cast<size_t>(i)], nullptr);
    }

    for (void * ptr : buffers) {
        free(ptr);
    }
    pthread_barrier_destroy(&barrier);
}

void spine_release_stream(int64_t stream) {
    auto * s = reinterpret_cast<MockStream *>(stream);
    if (s) {
        g_release_count.fetch_add(1, std::memory_order_relaxed);
        delete s;
    }
}

int64_t spine_grid(int64_t ctx, int /*dim*/) {
    auto * tile = reinterpret_cast<MockTileCtx *>(ctx);
    return tile ? tile->ith : 0;
}

void spine_ctx_sync(int64_t ctx) {
    auto * tile = reinterpret_cast<MockTileCtx *>(ctx);
    if (!tile || !tile->barrier) {
        return;
    }
    if (tile->ith == 0) {
        g_sync_count.fetch_add(1, std::memory_order_relaxed);
    }
    pthread_barrier_wait(tile->barrier);
}

int64_t spert_mock_sync_count(void) {
    return g_sync_count.load(std::memory_order_relaxed);
}

int64_t spert_mock_require_stream_count(void) {
    return g_require_count.load(std::memory_order_relaxed);
}

int64_t spert_mock_release_stream_count(void) {
    return g_release_count.load(std::memory_order_relaxed);
}

void spert_mock_reset_counts(void) {
    g_sync_count.store(0, std::memory_order_relaxed);
    g_require_count.store(0, std::memory_order_relaxed);
    g_release_count.store(0, std::memory_order_relaxed);
}

}  // extern "C"
