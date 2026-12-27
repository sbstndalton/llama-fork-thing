#pragma once

#include "ggml.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Internal custom op identifiers for tiered Hot-VRAM / Cold-RAM sparse KV paging
// and host-resident Lightning Indexer KV (all flag-gated, default OFF).
#define GGML_INTERNAL_OP_PAGED_SPARSE_FA    "ggml_internal_paged_sparse_fa"
#define GGML_INTERNAL_OP_HOST_INDEXER       "ggml_internal_host_indexer"
#define GGML_INTERNAL_OP_HOST_INDEXER_CPY   "ggml_internal_host_indexer_cpy"

#define GGML_PAGED_SPARSE_FA_MAGIC  0x50534641u
#define GGML_HOST_INDEXER_MAGIC     0x48494458u

// Per-layer immutable/context-lifetime metadata passed via op_params pointer to
// GGML_INTERNAL_OP_PAGED_SPARSE_FA. The pointed struct must outlive the graph.
typedef struct ggml_paged_sparse_fa_meta {
    uint32_t     magic;
    int32_t      is_paged;          // 0 = all KV in K_hot/V_hot; 1 = consult page_table + k_cold/v_cold
    int32_t      cold_is_usm_host;  // 1 = k_cold/v_cold allocated via per-device sycl::malloc_host USM
    int32_t      page_cells;        // cells per page (power of 2, e.g. 256)
    int32_t      n_pages;           // total logical pages
    int32_t      n_hot_cells;       // hot VRAM cell capacity
    int32_t      device_id;         // owning GPU device index (0, 1, ...)
    const void * k_cold_ptr;        // host DDR5 backing store for K [kv_size rows]
    const void * v_cold_ptr;        // host DDR5 backing store for V [kv_size rows]
    size_t       k_cold_nb1;        // row stride in bytes of k_cold_ptr
    size_t       v_cold_nb1;        // row stride in bytes of v_cold_ptr
} ggml_paged_sparse_fa_meta;

// Per-layer metadata passed via op_params pointer to
// GGML_INTERNAL_OP_HOST_INDEXER and GGML_INTERNAL_OP_HOST_INDEXER_CPY.
typedef struct ggml_host_indexer_meta {
    uint32_t     magic;
    int32_t      is_usm_host;       // 1 = k_host_ptr allocated via per-device sycl::malloc_host USM
    int32_t      device_id;         // owning GPU device index
    int32_t      k_type;            // ggml_type (e.g. GGML_TYPE_Q8_0)
    int64_t      n_embd;            // indexer head dim (e.g. 128)
    int64_t      kv_size;           // total cell capacity
    size_t       nbk2;              // row stride in bytes per cell
    size_t       nbk3;              // stream stride in bytes
    void       * k_host_ptr;        // host DDR5 backing store for indexer K
} ggml_host_indexer_meta;

#ifdef __cplusplus
}
#endif
