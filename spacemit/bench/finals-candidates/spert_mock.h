#pragma once
#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

int     ggml_backend_cpu_riscv64_spacemit_num_prefer_cores(void);
struct ggml_backend_buffer_type * ggml_backend_cpu_riscv64_spacemit_buffer_type(void);
int64_t spine_require_stream_with_config(int n_tiles, const int64_t * core_ids);
void    spine_parallel_dispatch_1d(int64_t stream, void * fn, void * user_data, int n_tiles);
void    spine_release_stream(int64_t stream);
int64_t spine_grid(int64_t ctx, int dim);
void    spine_ctx_sync(int64_t ctx);

int64_t spert_mock_sync_count(void);
int64_t spert_mock_require_stream_count(void);
int64_t spert_mock_release_stream_count(void);
void    spert_mock_reset_counts(void);

#ifdef __cplusplus
}

namespace spert {
struct SharedBufferView {
    void * data;
    size_t size;
};
namespace detail {
SharedBufferView ctx_shared_buffer();
}  // namespace detail
}  // namespace spert
#endif
