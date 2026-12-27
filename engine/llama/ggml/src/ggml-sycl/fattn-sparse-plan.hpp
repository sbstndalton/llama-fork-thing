#ifndef GGML_SYCL_FATTN_SPARSE_PLAN_HPP
#define GGML_SYCL_FATTN_SPARSE_PLAN_HPP

// Index arithmetic of the sparse prefill attention (GGML_SYCL_SPARSE_FA_PREFILL). No SYCL in here: the kernels and the
// CPU test (tests/test-sparse-fa-prefill.cpp) share it.
//
// A prompt ubatch is cut into tiles of BQ query rows. Each tile gets the ordered list of the cells that any of its rows
// may see (from the mask), then attends to those cells only, reading q8_0 / f16 K and V straight from the cache.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

static constexpr int64_t SPARSE_FA_PP_SCAN_WG   = 256;
static constexpr int64_t SPARSE_FA_PP_SCAN_PER  = 4;                                             // cells per work-item
static constexpr int64_t SPARSE_FA_PP_SCAN_BLK  = SPARSE_FA_PP_SCAN_WG * SPARSE_FA_PP_SCAN_PER;  // cells per work-group
static constexpr int64_t SPARSE_FA_PP_BQ        = 32;                  // query rows per tile
static constexpr int64_t SPARSE_FA_PP_RQ        = 8;                   // query rows per work-item (DPAS repeat count)
static constexpr int64_t SPARSE_FA_PP_MIN_ROWS  = 64;                  // decode and draft verify never come here
static constexpr int64_t SPARSE_FA_PP_MIN_KV    = 32768;               // below this the dense path is as fast
static constexpr int64_t SPARSE_FA_PP_MAX_BYTES = 24LL * 1024 * 1024;  // scratch per card

// GGML_SYCL_SPARSE_FA_PREFILL: unset, empty, 0 or anything that is not a positive number = off
inline bool ggml_sycl_sparse_fa_pp_parse_on(const char * e) {
    return e != nullptr && std::atoi(e) > 0;
}

// GGML_SYCL_SPARSE_FA_PREFILL_MIN_KV: smallest number of cells in the view, never below 4096
inline int64_t ggml_sycl_sparse_fa_pp_parse_min_kv(const char * e) {
    const int64_t v = e != nullptr ? (int64_t) std::atoll(e) : 0;
    if (v <= 0) {
        return SPARSE_FA_PP_MIN_KV;
    }
    return v < 4096 ? 4096 : v;
}

inline bool ggml_sycl_sparse_fa_pp_wanted(int64_t n_q, int64_t n_kv, int64_t n_kv_max, int64_t row_cap, int64_t min_kv) {
    return n_kv_max > 0 && n_q >= SPARSE_FA_PP_MIN_ROWS && n_q > row_cap && n_kv >= min_kv && n_kv >= 2 * n_kv_max;
}

struct ggml_sycl_sparse_fa_pp_plan {
    int64_t n_tiles;      // over the whole ubatch
    int64_t n_blk;        // scan blocks per tile
    int64_t chunk_tiles;  // tiles per launch, bounded by the scratch
};

inline int64_t ggml_sycl_sparse_fa_pp_tile_bytes(int64_t n_kv, int64_t n_blk) {
    // cell list | list length | cells per block | live bits per work-item
    return n_kv * 4 + 4 + n_blk * (4 + SPARSE_FA_PP_SCAN_WG);
}

inline ggml_sycl_sparse_fa_pp_plan ggml_sycl_sparse_fa_pp_make_plan(int64_t n_q, int64_t n_kv) {
    ggml_sycl_sparse_fa_pp_plan p;
    p.n_tiles = (n_q + SPARSE_FA_PP_BQ - 1) / SPARSE_FA_PP_BQ;
    p.n_blk   = (n_kv + SPARSE_FA_PP_SCAN_BLK - 1) / SPARSE_FA_PP_SCAN_BLK;
    int64_t c = SPARSE_FA_PP_MAX_BYTES / ggml_sycl_sparse_fa_pp_tile_bytes(n_kv, p.n_blk);
    c = c < 1 ? 1 : c;
    p.chunk_tiles = c < p.n_tiles ? c : p.n_tiles;
    return p;
}

// Bit j: cell base + j exists and is live in any of the bq rows. live(row, cell) reads the mask.
template <typename F>
inline uint32_t ggml_sycl_sparse_fa_pp_scan(int64_t base, int64_t n_kv, int64_t bq, F && live) {
    const uint32_t full = base + SPARSE_FA_PP_SCAN_PER <= n_kv ? 0xFu : (base < n_kv ? (1u << (n_kv - base)) - 1u : 0u);
    uint32_t m = 0;
    for (int64_t r = 0; r < bq && m != full; ++r) {
        for (int j = 0; j < (int) SPARSE_FA_PP_SCAN_PER; ++j) {
            if ((full & (1u << j)) && live(r, base + j)) {
                m |= 1u << j;
            }
        }
    }
    return m;
}

struct ggml_sycl_sparse_fa_pp_grid {
    int32_t wg;              // work-items per group
    int32_t n_items_per_kv;  // work-items with a job, per tile and K/V head
    int32_t n_wg_per_kv;     // groups per tile and K/V head
};

inline ggml_sycl_sparse_fa_pp_grid ggml_sycl_sparse_fa_pp_make_grid(int32_t wg, int32_t gqa) {
    ggml_sycl_sparse_fa_pp_grid g;
    g.wg             = wg;
    g.n_items_per_kv = (int32_t) (SPARSE_FA_PP_BQ / SPARSE_FA_PP_RQ) * gqa;
    g.n_wg_per_kv    = (g.n_items_per_kv + wg - 1) / wg;
    return g;
}

// What one work-item computes: rows [q_base, q_base + RQ), cut at q_tile_end, of query head h.
struct ggml_sycl_sparse_fa_pp_item {
    int32_t hkv;
    int32_t tile;        // within the launch
    int32_t h;
    int32_t q_base;
    int32_t q_tile_end;
    int32_t q_wg_start;  // the rows of the whole group, whose mask is shared through SLM
    int32_t q_wg_rows;
    bool    active;
};

inline ggml_sycl_sparse_fa_pp_item ggml_sycl_sparse_fa_pp_map(const ggml_sycl_sparse_fa_pp_grid & g, int32_t gqa,
        int32_t n_tiles, int32_t q_off, int32_t n_q_chunk, int32_t group, int32_t local) {
    const int32_t BQ = (int32_t) SPARSE_FA_PP_BQ;
    const int32_t RQ = (int32_t) SPARSE_FA_PP_RQ;

    ggml_sycl_sparse_fa_pp_item it;
    const int32_t per_kv = n_tiles * g.n_wg_per_kv;
    it.hkv               = group / per_kv;
    const int32_t rem    = group - it.hkv * per_kv;
    it.tile              = rem / g.n_wg_per_kv;
    const int32_t sub    = rem - it.tile * g.n_wg_per_kv;

    const int32_t w  = sub * g.wg + local;
    const int32_t qr = w / gqa;
    it.h             = it.hkv * gqa + (w - qr * gqa);
    const int32_t q0 = it.tile * BQ;
    const int32_t q1 = q0 + BQ < n_q_chunk ? q0 + BQ : n_q_chunk;
    it.q_base        = q_off + q0 + qr * RQ;
    it.q_tile_end    = q_off + q1;
    it.active        = w < g.n_items_per_kv && it.q_base < it.q_tile_end;

    const int32_t w_beg  = sub * g.wg;
    const int32_t w_end  = w_beg + g.wg < g.n_items_per_kv ? w_beg + g.wg : g.n_items_per_kv;
    const int32_t qr_min = w_beg / gqa;
    const int32_t qr_max = (w_end - 1) / gqa;
    it.q_wg_start        = q_off + q0 + qr_min * RQ;
    it.q_wg_rows         = (qr_max - qr_min + 1) * RQ;
    return it;
}

#endif // GGML_SYCL_FATTN_SPARSE_PLAN_HPP
