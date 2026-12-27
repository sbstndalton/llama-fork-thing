#include "paged-sparse-fa.hpp"

#include "cpy.hpp"
#include "dequantize.hpp"
#include "fattn-dpas.hpp"
#include "fattn-sparse-grid.hpp"
#include "fattn.hpp"
#include "lightning-indexer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

static constexpr int64_t PAGED_FA_PAD        = 256;
static constexpr int     PAGED_FA_SORT_MAX   = 4096;
static constexpr int     PAGED_FA_DECODE_MAX = 31;

static inline const ggml_paged_sparse_fa_meta * get_paged_fa_meta(const ggml_tensor * op) {
    uint64_t ptr_bits = 0;
    std::memcpy(&ptr_bits, &op->op_params[GGML_INTERNAL_OP_PARAMS + 0], sizeof(ptr_bits));
    const auto * m = reinterpret_cast<const ggml_paged_sparse_fa_meta *>(static_cast<uintptr_t>(ptr_bits));
    if (!m || m->magic != GGML_PAGED_SPARSE_FA_MAGIC) {
        return nullptr;
    }
    return m;
}

static inline float get_paged_fa_scale(const ggml_tensor * op) {
    float s = 0.0f;
    std::memcpy(&s, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(s));
    return s;
}

static inline int32_t get_paged_fa_n_kv(const ggml_tensor * op) {
    int32_t v = 0;
    std::memcpy(&v, &op->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(v));
    return v;
}

static inline const ggml_host_indexer_meta * get_host_idx_meta(const ggml_tensor * op) {
    uint64_t ptr_bits = 0;
    std::memcpy(&ptr_bits, &op->op_params[GGML_INTERNAL_OP_PARAMS + 0], sizeof(ptr_bits));
    const auto * m = reinterpret_cast<const ggml_host_indexer_meta *>(static_cast<uintptr_t>(ptr_bits));
    if (!m || m->magic != GGML_HOST_INDEXER_MAGIC) {
        return nullptr;
    }
    return m;
}

static inline int next_pow2_int(int v) {
    int p = 1;
    while (p < v && p < PAGED_FA_SORT_MAX) {
        p <<= 1;
    }
    return p;
}

// Single-row SLM bitonic sort of top_k indices in ascending order (decode n_q == 1).
// Filters out invalid indices (< 0 or >= n_kv), writes ascending unique list to d_idx and *d_cnt.
static void paged_fa_sort_single_row(
        sycl::queue * stream,
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ d_idx,
        int32_t * __restrict__ d_cnt,
        int32_t top_k,
        int32_t n_kv) {
    const int n_sort = next_pow2_int(top_k);
    constexpr int WG = 256;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> sIdx(sycl::range<1>((size_t) n_sort), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) {
                const int tid = (int) it.get_local_id(0);
                for (int i = tid; i < n_sort; i += WG) {
                    int32_t v = INT32_MAX;
                    if (i < top_k) {
                        const int32_t raw = indices[i];
                        if (raw >= 0 && raw < n_kv) {
                            v = raw;
                        }
                    }
                    sIdx[i] = v;
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int k = 2; k <= n_sort; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < n_sort; i += WG) {
                            const int ixj = i ^ j;
                            if (ixj > i) {
                                const bool asc = (i & k) == 0;
                                const int32_t a = sIdx[i];
                                const int32_t b = sIdx[ixj];
                                if ((asc && a > b) || (!asc && a < b)) {
                                    sIdx[i]   = b;
                                    sIdx[ixj] = a;
                                }
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }

                // Count valid entries and compact (dedup adjacent duplicates defensively).
                if (tid == 0) {
                    int32_t cnt = 0;
                    int32_t prev = -1;
                    for (int i = 0; i < n_sort; ++i) {
                        const int32_t v = sIdx[i];
                        if (v == INT32_MAX) {
                            break;
                        }
                        if (v != prev) {
                            d_idx[cnt++] = v;
                            prev = v;
                        }
                    }
                    *d_cnt = cnt;
                }
            });
    });
}

// Multi-row (2 <= n_q <= 31) deterministic ascending merge-dedup of top_k indices per query row.
// Step 1: sort each row in parallel in SLM (n_q workgroups).
// Step 2: k-way merge across n_q sorted rows into d_idx[0..*d_cnt-1] + d_row_mask[u] (bit r set iff row r picked d_idx[u]).
static void paged_fa_sort_merge_multi_row(
        sycl::queue * stream,
        const int32_t * __restrict__ indices,
        const size_t idx_s1,
        int32_t * __restrict__ d_row_sorted,
        int32_t * __restrict__ d_idx,
        uint32_t * __restrict__ d_row_mask,
        int32_t * __restrict__ d_cnt,
        int32_t n_q,
        int32_t top_k,
        int32_t n_kv,
        int32_t n_kv_g) {
    const int n_sort = next_pow2_int(top_k);
    constexpr int WG = 256;

    // Pass 1: sort each of the n_q rows in SLM in parallel
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> sIdx(sycl::range<1>((size_t) n_sort), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_q * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) {
                const int r   = (int) it.get_group(0);
                const int tid = (int) it.get_local_id(0);
                const int32_t * row_in = indices + (size_t) r * idx_s1;
                for (int i = tid; i < n_sort; i += WG) {
                    int32_t v = INT32_MAX;
                    if (i < top_k) {
                        const int32_t raw = row_in[i];
                        if (raw >= 0 && raw < n_kv) {
                            v = raw;
                        }
                    }
                    sIdx[i] = v;
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int k = 2; k <= n_sort; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < n_sort; i += WG) {
                            const int ixj = i ^ j;
                            if (ixj > i) {
                                const bool asc = (i & k) == 0;
                                const int32_t a = sIdx[i];
                                const int32_t b = sIdx[ixj];
                                if ((asc && a > b) || (!asc && a < b)) {
                                    sIdx[i]   = b;
                                    sIdx[ixj] = a;
                                }
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }

                int32_t * row_out = d_row_sorted + (size_t) r * (size_t) top_k;
                for (int i = tid; i < top_k; i += WG) {
                    row_out[i] = sIdx[i];
                }
            });
    });

    // Pass 2: fast SLM bitonic merge-dedup when n_q * top_k <= 8192 (covers MTP n_q=2,3,4 at top_k=2048!)
    const int total_pairs = n_q * top_k;
    if (total_pairs <= 8192) {
        int n_m = 1;
        while (n_m < total_pairs) {
            n_m <<= 1;
        }
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint32_t, 1> sKey(sycl::range<1>((size_t) n_m), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int tid = (int) it.get_local_id(0);
                    for (int i = tid; i < n_m; i += WG) {
                        uint32_t key = 0xFFFFFFFFu;
                        if (i < total_pairs) {
                            const int r = i / top_k;
                            const int j = i - r * top_k;
                            const int32_t c = d_row_sorted[(size_t) r * (size_t) top_k + (size_t) j];
                            if (c >= 0 && c < n_kv) {
                                key = ((uint32_t) c << 5) | (uint32_t) r;
                            }
                        }
                        sKey[i] = key;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int k = 2; k <= n_m; k <<= 1) {
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            for (int i = tid; i < n_m; i += WG) {
                                const int ixj = i ^ j;
                                if (ixj > i) {
                                    const bool asc = (i & k) == 0;
                                    const uint32_t a = sKey[i];
                                    const uint32_t b = sKey[ixj];
                                    if ((asc && a > b) || (!asc && a < b)) {
                                        sKey[i]   = b;
                                        sKey[ixj] = a;
                                    }
                                }
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                    }

                    // Compact unique cells & OR their row bitmasks in strictly ascending order
                    if (tid == 0) {
                        int32_t cnt = 0;
                        int32_t cur_c = -1;
                        uint32_t cur_m = 0u;
                        for (int i = 0; i < n_m; ++i) {
                            const uint32_t key = sKey[i];
                            if (key == 0xFFFFFFFFu) {
                                break;
                            }
                            const int32_t  c = (int32_t) (key >> 5);
                            const uint32_t r = key & 31u;
                            if (c == cur_c) {
                                cur_m |= (1u << r);
                            } else {
                                if (cur_c >= 0 && cnt < n_kv_g) {
                                    d_idx[cnt]      = cur_c;
                                    d_row_mask[cnt] = cur_m;
                                    ++cnt;
                                }
                                cur_c = c;
                                cur_m = (1u << r);
                            }
                        }
                        if (cur_c >= 0 && cnt < n_kv_g) {
                            d_idx[cnt]      = cur_c;
                            d_row_mask[cnt] = cur_m;
                            ++cnt;
                        }
                        *d_cnt = cnt;
                    }
                });
        });
    } else {
        // General k-way merge fallback for 5 <= n_q <= 31
        stream->single_task([=]() {
            int32_t pos[PAGED_FA_DECODE_MAX];
            for (int r = 0; r < n_q; ++r) {
                pos[r] = 0;
            }
            int32_t cnt = 0;
            while (cnt < n_kv_g) {
                int32_t min_c = INT32_MAX;
                for (int r = 0; r < n_q; ++r) {
                    if (pos[r] < top_k) {
                        const int32_t c = d_row_sorted[(size_t) r * (size_t) top_k + (size_t) pos[r]];
                        if (c < min_c) {
                            min_c = c;
                        }
                    }
                }
                if (min_c == INT32_MAX) {
                    break;
                }
                uint32_t rmask = 0u;
                for (int r = 0; r < n_q; ++r) {
                    while (pos[r] < top_k && d_row_sorted[(size_t) r * (size_t) top_k + (size_t) pos[r]] == min_c) {
                        rmask |= (1u << r);
                        ++pos[r];
                    }
                }
                d_idx[cnt]      = min_c;
                d_row_mask[cnt] = rmask;
                ++cnt;
            }
            *d_cnt = cnt;
        });
    }
}

// Fused paged K+V gather (uint4 vectorized) from Hot VRAM (K_hot/V_hot) + Cold SYCL_Host USM (K_cold/V_cold).
// Also builds compact active mask M_g[r, slot] using d_row_mask (or direct for n_q == 1).
static void paged_fa_gather_kv_and_mask(
        sycl::queue * stream,
        const uint8_t * __restrict__ k_hot,
        const uint8_t * __restrict__ v_hot,
        const uint8_t * __restrict__ k_cold,
        const uint8_t * __restrict__ v_cold,
        const int32_t * __restrict__ page_table,
        const sycl::half * __restrict__ mask,
        uint8_t * __restrict__ dst_k,
        uint8_t * __restrict__ dst_v,
        sycl::half * __restrict__ dst_mask,
        const int32_t * __restrict__ d_idx,
        const uint32_t * __restrict__ d_row_mask,
        const int32_t * __restrict__ d_cnt,
        size_t row_size,
        size_t k_hot_nb1,
        size_t v_hot_nb1,
        size_t k_cold_nb1,
        size_t v_cold_nb1,
        size_t mask_s1,
        int64_t n_kv_g,
        int64_t n_q,
        int32_t page_cells,
        int32_t n_pages,
        int32_t n_hot_pages,
        int32_t is_paged,
        bool vec4_ok) {
    const int32_t page_mask  = page_cells - 1;
    const int32_t page_shift = (page_cells > 0) ? __builtin_ctz((unsigned) page_cells) : 8;

    if (vec4_ok) {
        const size_t vecs = row_size / sizeof(sycl::uint4);
        size_t wg_s = 1, wg_v = 1, n_s_pad = 1, n_v_pad = 1;
        ggml_sycl_sparse_fa_gather_kv_vec4_grid(row_size, n_kv_g, wg_s, wg_v, n_s_pad, n_v_pad);
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_s_pad, n_v_pad), sycl::range<2>(wg_s, wg_v)),
            [=](sycl::nd_item<2> it) {
                const int64_t slot = (int64_t) it.get_global_id(0);
                const size_t  w    = it.get_global_id(1);
                if (slot >= n_kv_g || w >= vecs) {
                    return;
                }
                const int32_t cnt = *d_cnt;
                if (slot >= (int64_t) cnt) {
                    return;
                }
                const int32_t c = d_idx[slot];
                const uint8_t * sk_row = nullptr;
                const uint8_t * sv_row = nullptr;
                if (is_paged) {
                    const int32_t p = c >> page_shift;
                    const int32_t pt_slot = (p >= 0 && p < n_pages) ? page_table[p] : -1;
                    if (pt_slot >= 0 && pt_slot < n_hot_pages) {
                        const size_t phys = (size_t) pt_slot * (size_t) page_cells + (size_t) (c & page_mask);
                        sk_row = k_hot + phys * k_hot_nb1;
                        sv_row = v_hot + phys * v_hot_nb1;
                    } else {
                        sk_row = k_cold + (size_t) c * k_cold_nb1;
                        sv_row = v_cold + (size_t) c * v_cold_nb1;
                    }
                } else {
                    sk_row = k_hot + (size_t) c * k_hot_nb1;
                    sv_row = v_hot + (size_t) c * v_hot_nb1;
                }
                const size_t dst_off = (size_t) slot * row_size;
                ((sycl::uint4 *) (dst_k + dst_off))[w] = ((const sycl::uint4 *) sk_row)[w];
                ((sycl::uint4 *) (dst_v + dst_off))[w] = ((const sycl::uint4 *) sv_row)[w];
            });
    } else {
        const size_t words = row_size / sizeof(uint32_t);
        stream->parallel_for(
            sycl::range<2>((size_t) n_kv_g, words),
            [=](sycl::id<2> id) {
                const int64_t slot = (int64_t) id[0];
                const size_t  w    = id[1];
                if (slot >= (int64_t) *d_cnt) {
                    return;
                }
                const int32_t c = d_idx[slot];
                const uint8_t * sk_row = nullptr;
                const uint8_t * sv_row = nullptr;
                if (is_paged) {
                    const int32_t p = c >> page_shift;
                    const int32_t pt_slot = (p >= 0 && p < n_pages) ? page_table[p] : -1;
                    if (pt_slot >= 0 && pt_slot < n_hot_pages) {
                        const size_t phys = (size_t) pt_slot * (size_t) page_cells + (size_t) (c & page_mask);
                        sk_row = k_hot + phys * k_hot_nb1;
                        sv_row = v_hot + phys * v_hot_nb1;
                    } else {
                        sk_row = k_cold + (size_t) c * k_cold_nb1;
                        sv_row = v_cold + (size_t) c * v_cold_nb1;
                    }
                } else {
                    sk_row = k_hot + (size_t) c * k_hot_nb1;
                    sv_row = v_hot + (size_t) c * v_hot_nb1;
                }
                const size_t dst_off = (size_t) slot * row_size;
                ((uint32_t *) (dst_k + dst_off))[w] = ((const uint32_t *) sk_row)[w];
                ((uint32_t *) (dst_v + dst_off))[w] = ((const uint32_t *) sv_row)[w];
            });
    }

    // Active mask gather
    constexpr size_t WG = 256;
    const size_t n_s_pad = (size_t) GGML_PAD(n_kv_g, (int64_t) WG);
    const sycl::half ninf = sycl::half(-INFINITY);
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_q, n_s_pad), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> it) {
            const int64_t r    = (int64_t) it.get_global_id(0);
            const int64_t slot = (int64_t) it.get_global_id(1);
            if (slot >= n_kv_g) {
                return;
            }
            const int32_t cnt = *d_cnt;
            if (slot >= (int64_t) cnt) {
                dst_mask[(size_t) r * (size_t) n_kv_g + (size_t) slot] = ninf;
                return;
            }
            if (d_row_mask != nullptr && ((d_row_mask[slot] & (1u << (uint32_t) r)) == 0u)) {
                dst_mask[(size_t) r * (size_t) n_kv_g + (size_t) slot] = ninf;
                return;
            }
            const int32_t c = d_idx[slot];
            dst_mask[(size_t) r * (size_t) n_kv_g + (size_t) slot] = mask[(size_t) r * mask_s1 + (size_t) c];
        });
}

// Per-ubatch cold-KV VRAM staging for paged prefill (n_q > 31, n_kv > hot_cells).
// Deduplicates cold cells referenced by indices[n_q, top_k] across the ubatch and copies each
// unique cold K+V row ONCE via coalesced uint4 loads into VRAM scratch, cutting PCIe cold traffic
// by ~50-100x while returning bit-for-bit identical q8_0 bytes (overflow falls back to direct USM).
static constexpr int32_t PAGED_FA_PREFILL_STAGE_CAP = 16384; // ~8.5 MiB K+V transient scratch

static void paged_fa_stage_cold_prefill(
        sycl::queue * stream,
        const uint8_t * __restrict__ k_cold,
        const uint8_t * __restrict__ v_cold,
        const int32_t * __restrict__ page_table,
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ d_remap,
        int32_t * __restrict__ d_cold_cells,
        int32_t * __restrict__ d_stage_cnt,
        uint8_t * __restrict__ d_stage_k,
        uint8_t * __restrict__ d_stage_v,
        size_t row_sz,
        size_t k_cold_nb1,
        size_t v_cold_nb1,
        size_t idx_s1,
        int32_t n_q,
        int32_t top_k,
        int32_t n_kv,
        int32_t page_cells,
        int32_t n_pages,
        int32_t n_hot_pages,
        int32_t stage_cap,
        bool vec4_ok) {
    const int32_t pshift = (page_cells > 0) ? __builtin_ctz((unsigned) page_cells) : 8;

    // Step 1: reset d_remap[0..n_kv-1] = -1 and *d_stage_cnt = 0 using a kernel (strictly ordered on L0)
    constexpr size_t WG = 256;
    const size_t n_kv_pad = (size_t) GGML_PAD((int64_t) n_kv, (int64_t) WG);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_kv_pad), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
            const int32_t i = (int32_t) it.get_global_id(0);
            if (i == 0) {
                *d_stage_cnt = 0;
            }
            if (i < n_kv) {
                d_remap[i] = -1;
            }
        });

    // Step 2: deduplicate cold cells across all (t, j) in indices[n_q, top_k]
    const int64_t total_idx = (int64_t) n_q * (int64_t) top_k;
    const size_t  idx_pad   = (size_t) GGML_PAD(total_idx, (int64_t) WG);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(idx_pad), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            if (gid >= total_idx) {
                return;
            }
            const int32_t t = (int32_t) (gid / top_k);
            const int32_t j = (int32_t) (gid - (int64_t) t * top_k);
            const int32_t c = indices[(size_t) t * idx_s1 + (size_t) j];
            if (c < 0 || c >= n_kv) {
                return;
            }
            const int32_t p = c >> pshift;
            if (p >= 0 && p < n_pages && page_table[p] >= 0 && page_table[p] < n_hot_pages) {
                return; // already in Hot VRAM
            }
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> r_ref(d_remap[c]);
            int32_t expected = -1;
            if (r_ref.compare_exchange_strong(expected, -2)) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> c_ref(*d_stage_cnt);
                const int32_t slot = c_ref.fetch_add(1);
                if (slot < stage_cap) {
                    d_cold_cells[slot] = c;
                    r_ref.store(slot);
                } else {
                    r_ref.store(-1);
                }
            }
        });

    // Step 3: coalesced uint4 copy of each unique cold cell ONCE from Cold USM -> VRAM staging buffer
    if (vec4_ok) {
        const size_t vecs = row_sz / sizeof(sycl::uint4);
        size_t wg_s = 1, wg_v = 1, n_s_pad = 1, n_v_pad = 1;
        ggml_sycl_sparse_fa_gather_kv_vec4_grid(row_sz, stage_cap, wg_s, wg_v, n_s_pad, n_v_pad);
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_s_pad, n_v_pad), sycl::range<2>(wg_s, wg_v)),
            [=](sycl::nd_item<2> it) {
                const int32_t slot = (int32_t) it.get_global_id(0);
                const size_t  w    = it.get_global_id(1);
                const int32_t cnt  = sycl::min(*d_stage_cnt, stage_cap);
                if (slot >= cnt || w >= vecs) {
                    return;
                }
                const int32_t c = d_cold_cells[slot];
                const uint8_t * sk = k_cold + (size_t) c * k_cold_nb1;
                const uint8_t * sv = v_cold + (size_t) c * v_cold_nb1;
                const size_t dst_off = (size_t) slot * row_sz;
                ((sycl::uint4 *) (d_stage_k + dst_off))[w] = ((const sycl::uint4 *) sk)[w];
                ((sycl::uint4 *) (d_stage_v + dst_off))[w] = ((const sycl::uint4 *) sv)[w];
            });
    } else {
        const size_t words = row_sz / sizeof(uint32_t);
        stream->parallel_for(
            sycl::range<2>((size_t) stage_cap, words),
            [=](sycl::id<2> id) {
                const int32_t slot = (int32_t) id[0];
                const size_t  w    = id[1];
                const int32_t cnt  = sycl::min(*d_stage_cnt, stage_cap);
                if (slot >= cnt) {
                    return;
                }
                const int32_t c = d_cold_cells[slot];
                const uint8_t * sk = k_cold + (size_t) c * k_cold_nb1;
                const uint8_t * sv = v_cold + (size_t) c * v_cold_nb1;
                const size_t dst_off = (size_t) slot * row_sz;
                ((uint32_t *) (d_stage_k + dst_off))[w] = ((const uint32_t *) sk)[w];
                ((uint32_t *) (d_stage_v + dst_off))[w] = ((const uint32_t *) sv)[w];
            });
    }
}

// Direct Paged-Sparse Xe2 q8_0 FlashAttention kernel for prefill (n_q > 31, D=256, H=16, HKV=1).
// Eliminates the 512 MiB top_k_mask and attends ONLY to each query token's top_k sorted indices,
// reading HOT cells from VRAM K_hot/V_hot and COLD cells from pinned SYCL_Host USM K_cold/V_cold.
static void paged_fa_prefill_q8_0_d256_h16(
        sycl::queue * stream,
        const char * __restrict__ q_ptr,
        const uint8_t * __restrict__ k_hot,
        const uint8_t * __restrict__ v_hot,
        const uint8_t * __restrict__ k_cold,
        const uint8_t * __restrict__ v_cold,
        const uint8_t * __restrict__ k_stage,
        const uint8_t * __restrict__ v_stage,
        const int32_t * __restrict__ cold_remap,
        int32_t stage_cap,
        size_t stage_nb1,
        const int32_t * __restrict__ page_table,
        const int32_t * __restrict__ indices,
        const sycl::half * __restrict__ mask,
        float * __restrict__ dst_ptr,
        size_t q_nb1, size_t q_nb2,
        size_t k_hot_nb1, size_t v_hot_nb1,
        size_t k_cold_nb1, size_t v_cold_nb1,
        size_t idx_s1, size_t mask_s1,
        int32_t n_q, int32_t top_k, int32_t n_kv,
        int32_t page_cells, int32_t n_pages, int32_t n_hot_pages, int32_t is_paged,
        float kq_scale) {
    constexpr int D    = 256;
    constexpr int H    = 16;
    constexpr int SG   = 16;
    constexpr int WG   = H * SG; // 256 threads = 16 subgroups (1 per Q head) x 16 lanes (16 dims/lane)
    constexpr int TK   = 16;     // 16 keys per SLM tile
    constexpr int QK   = QK8_0;  // 32

    const int n_sort     = next_pow2_int(top_k);
    const int32_t pmask  = page_cells - 1;
    const int32_t pshift = (page_cells > 0) ? __builtin_ctz((unsigned) page_cells) : 8;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> sIdx(sycl::range<1>((size_t) n_sort), cgh);
        sycl::local_accessor<float,   1> sKV(sycl::range<1>((size_t) (TK * D)), cgh);
        sycl::local_accessor<float,   1> sM(sycl::range<1>((size_t) TK), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_q * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int t    = (int) it.get_group(0);
                const int tid  = (int) it.get_local_id(0);
                const int h    = tid >> 4;  // 0..15 query head
                const int lane = tid & 15;  // 0..15 dim chunk (16 floats/lane)
                const sycl::sub_group sg = it.get_sub_group();

                // Phase 0: load and sort this query row's top_k indices in SLM (ascending deterministic order)
                const int32_t * row_idx = indices + (size_t) t * idx_s1;
                for (int i = tid; i < n_sort; i += WG) {
                    int32_t v = INT32_MAX;
                    if (i < top_k) {
                        const int32_t raw = row_idx[i];
                        if (raw >= 0 && raw < n_kv) {
                            v = raw;
                        }
                    }
                    sIdx[i] = v;
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int k = 2; k <= n_sort; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < n_sort; i += WG) {
                            const int ixj = i ^ j;
                            if (ixj > i) {
                                const bool asc = (i & k) == 0;
                                const int32_t a = sIdx[i];
                                const int32_t b = sIdx[ixj];
                                if ((asc && a > b) || (!asc && a < b)) {
                                    sIdx[i]   = b;
                                    sIdx[ixj] = a;
                                }
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }

                // Phase 1: keep Q[h, t, 0..255] * kq_scale resident in registers across all 2048 keys
                const float * q_row = (const float *) (q_ptr + (size_t) t * q_nb1 + (size_t) h * q_nb2);
                float q_reg[16];
                float o_acc[16];
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    q_reg[d] = q_row[lane * 16 + d] * kq_scale;
                    o_acc[d] = 0.0f;
                }
                float m_max = -1.0e30f;
                float l_sum = 0.0f;

                const sycl::half * m_row = mask + (size_t) t * mask_s1;

                // Helper to resolve a logical cell to its Hot VRAM or Cold USM q8_0 row pointer
                auto resolve_row = [&](int32_t c, bool is_v) -> const uint8_t * {
                    const uint8_t * hot_base  = is_v ? v_hot : k_hot;
                    const uint8_t * cold_base = is_v ? v_cold : k_cold;
                    const size_t    hot_nb1   = is_v ? v_hot_nb1 : k_hot_nb1;
                    const size_t    cold_nb1  = is_v ? v_cold_nb1 : k_cold_nb1;
                    if (!is_paged) {
                        return hot_base + (size_t) c * hot_nb1;
                    }
                    const int32_t p = c >> pshift;
                    const int32_t pt_slot = (p >= 0 && p < n_pages) ? page_table[p] : -1;
                    if (pt_slot >= 0 && pt_slot < n_hot_pages) {
                        const size_t phys = (size_t) pt_slot * (size_t) page_cells + (size_t) (c & pmask);
                        return hot_base + phys * hot_nb1;
                    }
                    if (cold_remap != nullptr) {
                        const int32_t st_slot = cold_remap[c];
                        if (st_slot >= 0 && st_slot < stage_cap) {
                            const uint8_t * st_base = is_v ? v_stage : k_stage;
                            return st_base + (size_t) st_slot * stage_nb1;
                        }
                    }
                    return cold_base + (size_t) c * cold_nb1;
                };

                // Phase 2: tile over sorted top_k keys in groups of TK=16
                // 256 threads cooperate: thread tid owns key kk = tid >> 4 (0..15), half-block hb = tid & 15 (0..15)
                // -> block blk = hb >> 1 (0..7), half = hb & 1 (0..1 -> 16 q8_0 elements)!
                const int load_kk   = tid >> 4;
                const int load_blk  = (tid & 15) >> 1;
                const int load_half = tid & 1;

                for (int j0 = 0; j0 < top_k; j0 += TK) {
                    if (tid < TK) {
                        const int32_t c = (j0 + tid < top_k) ? sIdx[j0 + tid] : INT32_MAX;
                        const bool dup = (j0 + tid > 0 && c == sIdx[j0 + tid - 1]);
                        sM[tid] = (c < n_kv && !dup) ? static_cast<float>(m_row[c]) : -INFINITY;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // Skip tile if all 16 keys are masked -inf (early prompt tokens with < 2048 valid keys)
                    const int32_t c_load = (j0 + load_kk < top_k) ? sIdx[j0 + load_kk] : INT32_MAX;
                    const bool valid_load = (c_load < n_kv) && sycl::isfinite(sM[load_kk]);

                    // Load & dequantize 16 q8_0 K rows into sKV[16 * 256]
                    const int slm_base = load_kk * D + load_blk * QK + load_half * 16;
                    if (valid_load) {
                        const block_q8_0 * blk_ptr = (const block_q8_0 *) resolve_row(c_load, false) + load_blk;
                        const float d_sc = static_cast<float>(blk_ptr->d);
                        const int8_t * qs = blk_ptr->qs + load_half * 16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            sKV[slm_base + e] = static_cast<float>(qs[e]) * d_sc;
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            sKV[slm_base + e] = 0.0f;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // Compute 16 Q.K scores for head h across 16 lanes
                    float scores[TK];
                    float tile_max = m_max;
#pragma unroll
                    for (int kk = 0; kk < TK; ++kk) {
                        const float mv = sM[kk];
                        if (!sycl::isfinite(mv)) {
                            scores[kk] = -INFINITY;
                        } else {
                            const int k_off = kk * D + lane * 16;
                            float dot = 0.0f;
#pragma unroll
                            for (int d = 0; d < 16; ++d) {
                                dot = sycl::fma(q_reg[d], sKV[k_off + d], dot);
                            }
                            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) + mv;
                            scores[kk] = dot;
                            tile_max = sycl::fmax(tile_max, dot);
                        }
                    }

                    // Online softmax rescale
                    float p_w[TK];
                    if (tile_max > -1.0e29f) {
                        const float alpha = (m_max > -1.0e29f) ? sycl::exp(m_max - tile_max) : 0.0f;
                        l_sum *= alpha;
#pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            o_acc[d] *= alpha;
                        }
                        m_max = tile_max;
#pragma unroll
                        for (int kk = 0; kk < TK; ++kk) {
                            const float p = sycl::isfinite(scores[kk]) ? sycl::exp(scores[kk] - m_max) : 0.0f;
                            p_w[kk] = p;
                            l_sum += p;
                        }
                    } else {
#pragma unroll
                        for (int kk = 0; kk < TK; ++kk) {
                            p_w[kk] = 0.0f;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // Load & dequantize 16 q8_0 V rows into sKV[16 * 256]
                    if (valid_load) {
                        const block_q8_0 * blk_ptr = (const block_q8_0 *) resolve_row(c_load, true) + load_blk;
                        const float d_sc = static_cast<float>(blk_ptr->d);
                        const int8_t * qs = blk_ptr->qs + load_half * 16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            sKV[slm_base + e] = static_cast<float>(qs[e]) * d_sc;
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            sKV[slm_base + e] = 0.0f;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // Accumulate O += sum_kk p_w[kk] * V[kk]
#pragma unroll
                    for (int kk = 0; kk < TK; ++kk) {
                        const float pw = p_w[kk];
                        if (pw > 0.0f) {
                            const int v_off = kk * D + lane * 16;
#pragma unroll
                            for (int d = 0; d < 16; ++d) {
                                o_acc[d] = sycl::fma(pw, sKV[v_off + d], o_acc[d]);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                // Write output dst[d, h, t] (shape [D=256, H=16, n_q, 1], contiguous)
                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                float * out_row = dst_ptr + ((size_t) t * H + (size_t) h) * D + (size_t) lane * 16;
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    out_row[d] = o_acc[d] * inv_l;
                }
            });
    });
}

} // namespace

bool ggml_sycl_internal_paged_sparse_fa_supported(int device, const ggml_tensor * op) {
    const auto * meta = get_paged_fa_meta(op);
    if (!meta) {
        return false;
    }
    if (meta->device_id >= 0 && meta->device_id != device) {
        return false;
    }
    const ggml_tensor * Q       = op->src[0];
    const ggml_tensor * K_hot   = op->src[1];
    const ggml_tensor * V_hot   = op->src[2];
    const ggml_tensor * indices = op->src[3];
    const ggml_tensor * mask    = op->src[4];
    const ggml_tensor * pt      = op->src[5];
    if (!Q || !K_hot || !V_hot || !indices || !mask || !pt) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 ||
        K_hot->type != GGML_TYPE_Q8_0 || V_hot->type != GGML_TYPE_Q8_0 ||
        indices->type != GGML_TYPE_I32 || mask->type != GGML_TYPE_F16 ||
        pt->type != GGML_TYPE_I32) {
        return false;
    }
    if (Q->ne[0] != 256 || K_hot->ne[0] != 256 || V_hot->ne[0] != 256 ||
        Q->ne[2] != 16 || K_hot->ne[2] != 1 || V_hot->ne[2] != 1 ||
        Q->ne[3] != 1 || K_hot->ne[3] != 1 || V_hot->ne[3] != 1) {
        return false;
    }
    if (indices->ne[0] <= 0 || indices->ne[0] > PAGED_FA_SORT_MAX || indices->ne[1] != Q->ne[1]) {
        return false;
    }
    if (meta->is_paged) {
        if (!meta->k_cold_ptr || !meta->v_cold_ptr || !meta->cold_is_usm_host) {
            return false;
        }
        if (meta->page_cells <= 0 || (meta->page_cells & (meta->page_cells - 1)) != 0) {
            return false;
        }
    }
    return true;
}

void ggml_sycl_op_paged_sparse_fa(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_set_device(ctx.device);

    const auto * meta = get_paged_fa_meta(dst);
    GGML_ASSERT(meta != nullptr);

    ggml_tensor * Q       = dst->src[0];
    ggml_tensor * K_hot   = dst->src[1];
    ggml_tensor * V_hot   = dst->src[2];
    ggml_tensor * indices = dst->src[3];
    ggml_tensor * mask    = dst->src[4];
    ggml_tensor * pt      = dst->src[5];

    const int32_t n_q     = (int32_t) Q->ne[1];
    const int32_t top_k   = (int32_t) indices->ne[0];
    const int32_t n_kv    = get_paged_fa_n_kv(dst);
    const float   kq_scale = get_paged_fa_scale(dst);
    const size_t  idx_s1  = indices->nb[1] / sizeof(int32_t);
    const size_t  mask_s1 = mask->nb[1] / sizeof(sycl::half);
    const size_t  row_sz  = ggml_row_size(K_hot->type, K_hot->ne[0]); // 272 bytes for q8_0 D=256

    dpct::queue_ptr stream = ctx.stream();

    static std::atomic<bool> logged_once{ false };
    if (!logged_once.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[sycl-paged-sparse-fa] active (dev=%d, is_paged=%d, hot_cells=%d, page_cells=%d, top_k=%d, n_kv=%d, n_q=%d)\n",
                      ctx.device, meta->is_paged, meta->n_hot_cells, meta->page_cells, top_k, n_kv, n_q);
    }

    static const int paged_dbg = ggml_sycl_get_env("GGML_SYCL_PAGED_FA_DEBUG", 0);
    const int64_t n_kv_g = std::min<int64_t>(
        GGML_PAD((int64_t) n_q * (int64_t) top_k, PAGED_FA_PAD),
        GGML_PAD((int64_t) n_kv, PAGED_FA_PAD));
    const int64_t n_rows_m = std::max<int64_t>((int64_t) n_q, mask->ne[1]);

    // Check Xe2 XMX fattn-dpas eligibility up front before allocating gather scratch.
    // Never fall back to ggml_sycl_flash_attn_ext() on a GGML_OP_CUSTOM dst (TILE/ONEDNN
    // expect extra scratch bytes past dst->data); route !use_dpas cleanly to the native
    // q8_0 paged-sparse kernel below instead.
    bool use_dpas = false;
    ggml_tensor K_g = *K_hot;
    ggml_tensor V_g = *V_hot;
    ggml_tensor M_g = *mask;
    ggml_tensor dst_g = *dst;
    if (n_q <= PAGED_FA_DECODE_MAX) {
        K_g.ne[1]     = n_kv_g;
        K_g.nb[1]     = row_sz;
        K_g.nb[2]     = (size_t) n_kv_g * row_sz;
        K_g.nb[3]     = K_g.nb[2];
        K_g.view_src  = nullptr;
        K_g.view_offs = 0;

        V_g.ne[1]     = n_kv_g;
        V_g.nb[1]     = row_sz;
        V_g.nb[2]     = (size_t) n_kv_g * row_sz;
        V_g.nb[3]     = V_g.nb[2];
        V_g.view_src  = nullptr;
        V_g.view_offs = 0;

        M_g.ne[0]     = n_kv_g;
        M_g.ne[1]     = n_rows_m;
        M_g.ne[2]     = 1;
        M_g.ne[3]     = 1;
        M_g.nb[0]     = sizeof(sycl::half);
        M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
        M_g.nb[2]     = M_g.nb[1] * (size_t) n_rows_m;
        M_g.nb[3]     = M_g.nb[2];
        M_g.view_src  = nullptr;
        M_g.view_offs = 0;

        dst_g.op          = GGML_OP_FLASH_ATTN_EXT;
        dst_g.src[0]      = Q;
        dst_g.src[1]      = &K_g;
        dst_g.src[2]      = &V_g;
        dst_g.src[3]      = &M_g;
        for (int s = 4; s < GGML_MAX_SRC; ++s) {
            dst_g.src[s] = nullptr;
        }
        std::memset(dst_g.op_params, 0, sizeof(dst_g.op_params));
        std::memcpy((float *) dst_g.op_params + 0, &kq_scale, sizeof(float));

        use_dpas = ggml_sycl_flash_attn_ext_dpas_supported(ctx.device, &dst_g);
    }

    if (n_q <= PAGED_FA_DECODE_MAX && use_dpas) {
        // Decode / MTP path: sort & merge-dedup selected indices, fused paged uint4 K+V+mask gather,
        // then dispatch exact Xe2 XMX fattn-dpas (with d_kv_limit = d_cnt) over <= n_q * top_k cells!
        ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_g);
        ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 1);
        ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_kv_g * row_sz);
        ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_kv_g * row_sz);
        ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * (size_t) n_kv_g);
        ggml_sycl_pool_alloc<int32_t>    rsort_alloc;
        ggml_sycl_pool_alloc<uint32_t>   rmask_alloc;

        int32_t *    d_idx  = idx_alloc.get();
        int32_t *    d_cnt  = cnt_alloc.get();
        uint8_t *    d_K    = k_alloc.get();
        uint8_t *    d_V    = v_alloc.get();
        sycl::half * d_mask = m_alloc.get();
        uint32_t *   d_rmask = nullptr;

        if (paged_dbg) {
            fprintf(stderr, "[PSFA-DBG] enter dev=%d n_q=%d top_k=%d n_kv=%d n_kv_g=%lld is_paged=%d hot=%d K_hot=%p V_hot=%p K_cold=%p pt=%p idx=%p mask=%p dst=%p\n",
                    ctx.device, n_q, top_k, n_kv, (long long) n_kv_g, meta->is_paged, meta->n_hot_cells,
                    K_hot->data, V_hot->data, meta->k_cold_ptr, pt->data, indices->data, mask->data, dst->data);
            fflush(stderr);
        }

        if (n_q == 1) {
            paged_fa_sort_single_row(stream, (const int32_t *) indices->data, d_idx, d_cnt, top_k, n_kv);
        } else {
            rsort_alloc.alloc(ctx.pool(), (size_t) n_q * (size_t) top_k);
            rmask_alloc.alloc(ctx.pool(), (size_t) n_kv_g);
            d_rmask = rmask_alloc.get();
            paged_fa_sort_merge_multi_row(
                stream, (const int32_t *) indices->data, idx_s1,
                rsort_alloc.get(), d_idx, d_rmask, d_cnt,
                n_q, top_k, n_kv, (int32_t) n_kv_g);
        }
        if (paged_dbg) {
            int32_t h_cnt = -1;
            stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t)).wait();
            fprintf(stderr, "[PSFA-DBG] step1 sort OK dev=%d n_q=%d h_cnt=%d\n", ctx.device, n_q, h_cnt);
            fflush(stderr);
        }

        const bool vec4_ok =
            (row_sz % 16 == 0) &&
            ((uintptr_t) K_hot->data % 16 == 0) && ((uintptr_t) V_hot->data % 16 == 0) &&
            ((uintptr_t) d_K % 16 == 0) && ((uintptr_t) d_V % 16 == 0) &&
            (K_hot->nb[1] % 16 == 0) && (V_hot->nb[1] % 16 == 0) &&
            (!meta->is_paged || (
                ((uintptr_t) meta->k_cold_ptr % 16 == 0) &&
                ((uintptr_t) meta->v_cold_ptr % 16 == 0) &&
                (meta->k_cold_nb1 % 16 == 0) && (meta->v_cold_nb1 % 16 == 0)));

        paged_fa_gather_kv_and_mask(
            stream,
            (const uint8_t *) K_hot->data, (const uint8_t *) V_hot->data,
            (const uint8_t *) meta->k_cold_ptr, (const uint8_t *) meta->v_cold_ptr,
            (const int32_t *) pt->data,
            (const sycl::half *) mask->data,
            d_K, d_V, d_mask,
            d_idx, d_rmask, d_cnt,
            row_sz,
            K_hot->nb[1], V_hot->nb[1],
            meta->k_cold_nb1, meta->v_cold_nb1,
            mask_s1, n_kv_g, n_q,
            meta->page_cells, meta->n_pages, meta->n_hot_cells / meta->page_cells, meta->is_paged, vec4_ok);
        if (paged_dbg) {
            stream->wait();
            fprintf(stderr, "[PSFA-DBG] step2 gather OK dev=%d vec4=%d\n", ctx.device, (int) vec4_ok);
            fflush(stderr);
        }

        // Bind gathered pool buffers to the pre-validated FA descriptors and invoke Xe2 XMX fattn-dpas.
        K_g.data = d_K;
        V_g.data = d_V;
        M_g.data = d_mask;

        ggml_sycl_flash_attn_ext_dpas(ctx, &dst_g, d_cnt);
        if (paged_dbg) {
            stream->wait();
            fprintf(stderr, "[PSFA-DBG] step3 fa OK dev=%d use_dpas=1\n", ctx.device);
            fflush(stderr);
        }
        return;
    }

    // Prefill / non-DPAS fallback path (n_q > 31 or !use_dpas): Direct Paged-Sparse q8_0 FlashAttention kernel
    // When paged and n_kv exceeds hot_cells, deduplicate & stage unique cold rows ONCE into VRAM.
    static const int prefill_stage_en = ggml_sycl_get_env("GGML_SYCL_PAGED_PREFILL_STAGE", 1);
    ggml_sycl_pool_alloc<int32_t> remap_alloc;
    ggml_sycl_pool_alloc<int32_t> ccells_alloc;
    ggml_sycl_pool_alloc<int32_t> scnt_alloc;
    ggml_sycl_pool_alloc<uint8_t> sk_alloc;
    ggml_sycl_pool_alloc<uint8_t> sv_alloc;
    const uint8_t * k_stage_ptr  = nullptr;
    const uint8_t * v_stage_ptr  = nullptr;
    const int32_t * remap_ptr    = nullptr;
    int32_t         stage_cap    = 0;

    if (prefill_stage_en > 0 && meta->is_paged && n_kv > meta->n_hot_cells) {
        stage_cap = std::min<int32_t>(PAGED_FA_PREFILL_STAGE_CAP, n_kv);
        remap_alloc.alloc(ctx.pool(), (size_t) n_kv);
        ccells_alloc.alloc(ctx.pool(), (size_t) stage_cap);
        scnt_alloc.alloc(ctx.pool(), 1);
        sk_alloc.alloc(ctx.pool(), (size_t) stage_cap * row_sz);
        sv_alloc.alloc(ctx.pool(), (size_t) stage_cap * row_sz);

        const bool st_vec4 =
            (row_sz % 16 == 0) &&
            ((uintptr_t) meta->k_cold_ptr % 16 == 0) && ((uintptr_t) meta->v_cold_ptr % 16 == 0) &&
            ((uintptr_t) sk_alloc.get() % 16 == 0) && ((uintptr_t) sv_alloc.get() % 16 == 0) &&
            (meta->k_cold_nb1 % 16 == 0) && (meta->v_cold_nb1 % 16 == 0);

        paged_fa_stage_cold_prefill(
            stream,
            (const uint8_t *) meta->k_cold_ptr, (const uint8_t *) meta->v_cold_ptr,
            (const int32_t *) pt->data,
            (const int32_t *) indices->data,
            remap_alloc.get(), ccells_alloc.get(), scnt_alloc.get(),
            sk_alloc.get(), sv_alloc.get(),
            row_sz, meta->k_cold_nb1, meta->v_cold_nb1,
            idx_s1, n_q, top_k, n_kv,
            meta->page_cells, meta->n_pages, meta->n_hot_cells / meta->page_cells, stage_cap, st_vec4);

        k_stage_ptr = sk_alloc.get();
        v_stage_ptr = sv_alloc.get();
        remap_ptr   = remap_alloc.get();
    }

    paged_fa_prefill_q8_0_d256_h16(
        stream,
        (const char *) Q->data,
        (const uint8_t *) K_hot->data, (const uint8_t *) V_hot->data,
        (const uint8_t *) meta->k_cold_ptr, (const uint8_t *) meta->v_cold_ptr,
        k_stage_ptr, v_stage_ptr, remap_ptr, stage_cap, row_sz,
        (const int32_t *) pt->data,
        (const int32_t *) indices->data,
        (const sycl::half *) mask->data,
        (float *) dst->data,
        Q->nb[1], Q->nb[2],
        K_hot->nb[1], V_hot->nb[1],
        meta->k_cold_nb1, meta->v_cold_nb1,
        idx_s1, mask_s1,
        n_q, top_k, n_kv,
        meta->page_cells, meta->n_pages, meta->n_hot_cells / meta->page_cells, meta->is_paged,
        kq_scale);
}

bool ggml_sycl_internal_host_indexer_supported(int device, const ggml_tensor * op) {
    const auto * meta = get_host_idx_meta(op);
    if (!meta || !meta->k_host_ptr || !meta->is_usm_host) {
        return false;
    }
    if (meta->device_id >= 0 && meta->device_id != device) {
        return false;
    }
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * w = op->src[1];
    const ggml_tensor * m = op->src[2];
    if (!q || !w || !m) {
        return false;
    }
    return op->type == GGML_TYPE_F32 &&
           q->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F16 &&
           meta->k_type == GGML_TYPE_Q8_0 && q->ne[0] == meta->n_embd && q->ne[0] == WARP_SIZE * 8;
}

void ggml_sycl_op_host_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_set_device(ctx.device);

    const auto * meta = get_host_idx_meta(dst);
    GGML_ASSERT(meta != nullptr && meta->k_host_ptr != nullptr);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * m = dst->src[2];

    // Synthesize a shallow K tensor pointing at the device-context sycl::malloc_host USM buffer.
    // Because K is not a graph src tensor, ggml_backend_sched reserves 0 MiB VRAM for it.
    ggml_tensor k_view = {};
    k_view.type  = (ggml_type) meta->k_type;
    k_view.ne[0] = meta->n_embd;
    k_view.ne[1] = 1;
    k_view.ne[2] = dst->ne[0]; // n_kv
    k_view.ne[3] = q->ne[3];   // n_stream
    k_view.nb[0] = ggml_type_size(k_view.type);
    k_view.nb[1] = meta->nbk2;
    k_view.nb[2] = meta->nbk2;
    k_view.nb[3] = meta->nbk3;
    k_view.data  = meta->k_host_ptr;

    ggml_tensor dst_li = *dst;
    dst_li.op     = GGML_OP_LIGHTNING_INDEXER;
    dst_li.src[0] = const_cast<ggml_tensor *>(q);
    dst_li.src[1] = &k_view;
    dst_li.src[2] = const_cast<ggml_tensor *>(w);
    dst_li.src[3] = const_cast<ggml_tensor *>(m);

    static std::atomic<bool> logged_once{ false };
    if (!logged_once.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[sycl-host-indexer] direct SYCL_Host USM lightning_indexer active (dev=%d, n_embd=%lld, n_kv=%lld, n_batch=%lld)\n",
                      ctx.device, (long long) meta->n_embd, (long long) dst->ne[0], (long long) q->ne[2]);
    }

    ggml_sycl_op_lightning_indexer(ctx, &dst_li);
}

bool ggml_sycl_internal_host_indexer_cpy_supported(int device, const ggml_tensor * op) {
    const auto * meta = get_host_idx_meta(op);
    if (!meta || !meta->k_host_ptr || !meta->is_usm_host) {
        return false;
    }
    if (meta->device_id >= 0 && meta->device_id != device) {
        return false;
    }
    const ggml_tensor * k_cur  = op->src[0];
    const ggml_tensor * k_idxs = op->src[1];
    if (!k_cur || !k_idxs) {
        return false;
    }
    return k_cur->type == GGML_TYPE_F32 && k_idxs->type == GGML_TYPE_I64 &&
           meta->k_type == GGML_TYPE_Q8_0 && (k_cur->ne[0] % QK8_0 == 0) &&
           k_cur->ne[0] == meta->n_embd;
}

void ggml_sycl_op_host_indexer_cpy(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_set_device(ctx.device);

    const auto * meta = get_host_idx_meta(dst);
    GGML_ASSERT(meta != nullptr && meta->k_host_ptr != nullptr);

    const ggml_tensor * k_cur  = dst->src[0]; // [dim, 1, n_tokens] or [dim, n_tokens] F32
    const ggml_tensor * k_idxs = dst->src[1]; // [n_tokens] I64

    const int64_t dim      = k_cur->ne[0];
    const int64_t n_blocks = dim / QK8_0;
    const int64_t n_tokens = k_idxs->ne[0];
    const size_t  k_nb_tok = (k_cur->ne[2] == n_tokens) ? k_cur->nb[2] : k_cur->nb[1];

    const char *    src_d  = (const char *) k_cur->data;
    const int64_t * idxs_d = (const int64_t *) k_idxs->data;
    uint8_t *       dst_h  = (uint8_t *) meta->k_host_ptr;
    const size_t    nbk2   = meta->nbk2;
    const int64_t   kv_cap = meta->kv_size;

    const int64_t total_blocks = n_tokens * n_blocks;
    constexpr int WG = 64;
    const size_t global = (size_t) GGML_PAD(total_blocks, (int64_t) WG);

    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
            const int64_t bid = (int64_t) it.get_global_id(0);
            if (bid >= total_blocks) {
                return;
            }
            const int64_t tok = bid / n_blocks;
            const int64_t blk = bid - tok * n_blocks;
            const int64_t cell = idxs_d[tok];
            if (cell < 0 || cell >= kv_cap) {
                return;
            }
            const char * src_blk = src_d + (size_t) tok * k_nb_tok + (size_t) blk * QK8_0 * sizeof(float);
            char * dst_blk = (char *) (dst_h + (size_t) cell * nbk2) + (size_t) blk * sizeof(block_q8_0);
            cpy_blck_f32_q8_0(src_blk, dst_blk);
        });
}
