#ifndef GGML_SYCL_FATTN_SPARSE_ESIMD_HPP
#define GGML_SYCL_FATTN_SPARSE_ESIMD_HPP

#include "common.hpp"

// Sparse prefill attention on Xe2 XMX: every tile of query rows attends to its own list of cells. Reads q8_0 / f16 K and V
// from the cache itself: no f16 copy of the cache, no gather buffer, no host wait.
bool ggml_sycl_flash_attn_ext_sparse_esimd_supported(dpct::queue_ptr stream, const ggml_tensor * dst);

void ggml_sycl_flash_attn_ext_sparse_esimd_launch(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                                  const int32_t * indices, const int32_t * tile_cnt,
                                                  int64_t q_off, int64_t n_q_chunk, int64_t n_tiles);

#endif // GGML_SYCL_FATTN_SPARSE_ESIMD_HPP
