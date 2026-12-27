#include "fattn.hpp"
#include "fattn-sparse.hpp"
#include "fattn-sparse-grid.hpp"
#include "fattn-sparse-plan.hpp"
#include "fattn-sparse-esimd.hpp"
#include "fattn-dpas.hpp"
#include <algorithm>
#include <cstdlib>

#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int64_t SPARSE_FA_PAD       = 256;
static constexpr int64_t SPARSE_FA_MIN_RATIO = 2;

extern int g_ggml_sycl_enable_sparse_fa;
extern int g_ggml_sycl_debug_sparse_fa;
extern int g_ggml_sycl_sparse_fa_margin;
extern int g_ggml_sycl_sparse_fa_max_rows;

static int sparse_fa_enabled(void) {
    return g_ggml_sycl_enable_sparse_fa;
}

static int sparse_fa_debug(void) {
    return g_ggml_sycl_debug_sparse_fa;
}

// slack above n_kv_max; callers may exceed the hint by a few always-attended positions
static int sparse_fa_margin(void) {
    return g_ggml_sycl_sparse_fa_margin;
}

// GGML_SYCL_SPARSE_FA_MAX_ROWS: 0 (unset) = single-token decode only with the atomic compaction below (unchanged).
// N > 0 = up to N query rows (MTP verify), with the ordered compaction: a cell finite in any row, in index order.
static int sparse_fa_max_rows(void) {
    return g_ggml_sycl_sparse_fa_max_rows;
}

// GGML_SYCL_SPARSE_FA_FAST=1: fused uint4 K+V gather skipping padding + dynamic d_kv_limit in fattn-dpas
static int sparse_fa_fast(void) {
    static const int v = []() {
        const char * e = std::getenv("GGML_SYCL_SPARSE_FA_FAST");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

static void sparse_fa_gather_kv_vec4(sycl::queue * stream,
                                     const uint8_t * __restrict__ src_k,
                                     const uint8_t * __restrict__ src_v,
                                     uint8_t * __restrict__ dst_k,
                                     uint8_t * __restrict__ dst_v,
                                     const int32_t * __restrict__ indices,
                                     const int32_t * __restrict__ count,
                                     const size_t row_size,
                                     const size_t k_nb1, const size_t k_nb2,
                                     const size_t v_nb1, const size_t v_nb2,
                                     const int64_t n_kv_g,
                                     const int64_t n_head) {
    const size_t vecs = row_size / sizeof(sycl::uint4);
    size_t wg_s = 1, wg_v = 1, n_s_pad = 1, n_v_pad = 1;
    // wg_v and wg_s are not guaranteed powers of two (e.g. q8_0 KV at D=256: row_size=272B -> vecs=17, wg_v=17, wg_s=15;
    // D=512: row_size=544B -> vecs=34, wg_v=34, wg_s=7), so GGML_PAD (bitmask) produces a non-multiple global size
    // and throws "Non-uniform work-groups are not supported by the target device".
    ggml_sycl_sparse_fa_gather_kv_vec4_grid(row_size, n_kv_g, wg_s, wg_v, n_s_pad, n_v_pad);

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_head, n_s_pad, n_v_pad),
                          sycl::range<3>(1, wg_s, wg_v)),
        [=](sycl::nd_item<3> it) {
            const int64_t h    = (int64_t) it.get_global_id(0);
            const int64_t slot = (int64_t) it.get_global_id(1);
            const size_t  w    = it.get_global_id(2);
            if (slot >= n_kv_g || w >= vecs) {
                return;
            }
            if (slot >= (int64_t) *count) {
                return;
            }
            const int32_t idx = indices[slot];
            const size_t dst_off = ((size_t) (h * n_kv_g + slot)) * row_size;
            const sycl::uint4 * sk = (const sycl::uint4 *) (src_k + (size_t) idx * k_nb1 + (size_t) h * k_nb2);
            const sycl::uint4 * sv = (const sycl::uint4 *) (src_v + (size_t) idx * v_nb1 + (size_t) h * v_nb2);
            ((sycl::uint4 *) (dst_k + dst_off))[w] = sk[w];
            ((sycl::uint4 *) (dst_v + dst_off))[w] = sv[w];
        });
}

static void sparse_fa_gather_mask_active(sycl::queue * stream,
                                         const sycl::half * __restrict__ mask,
                                         sycl::half * __restrict__ mask_g,
                                         const int32_t * __restrict__ indices,
                                         const int32_t * __restrict__ count,
                                         const int64_t n_kv_g,
                                         const int64_t n_rows,
                                         const size_t mask_s1) {
    constexpr size_t WG = 256;
    const size_t n_s_pad = (size_t) GGML_PAD(n_kv_g, (int64_t) WG);
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_rows, n_s_pad), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> it) {
            const int64_t r    = (int64_t) it.get_global_id(0);
            const int64_t slot = (int64_t) it.get_global_id(1);
            if (slot >= n_kv_g || slot >= (int64_t) *count) {
                return;
            }
            mask_g[(size_t) r * n_kv_g + slot] = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
        });
}

// Unordered output is fine: softmax over the selected set is permutation invariant.
static void sparse_fa_compact_mask(sycl::queue * stream,
                                   const sycl::half * __restrict__ mask,
                                   int32_t * __restrict__ indices,
                                   int32_t * __restrict__ count,
                                   const int64_t n_kv,
                                   const int64_t n_kv_g) {
    constexpr size_t WG = 256;
    const size_t global = (size_t) GGML_PAD(n_kv, (int64_t) WG);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t i = (int64_t) item.get_global_id(0);
            if (i >= n_kv || !sycl::isfinite((float) mask[i])) {
                return;
            }

            sycl::atomic_ref<int32_t,
                             sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(*count);

            const int32_t pos = ctr.fetch_add(1);
            if (pos < (int32_t) n_kv_g) {
                indices[pos] = (int32_t) i;
            }
        });
}

static constexpr int     SPARSE_FA_SCAN_WG  = 256;
static constexpr int     SPARSE_FA_SCAN_PER = 4;                                    // cells per work-item
static constexpr int64_t SPARSE_FA_SCAN_BLK = SPARSE_FA_SCAN_WG * SPARSE_FA_SCAN_PER;

// Ordered compaction over the first n_q mask rows: keeps cell i if it is finite in any row, writes the kept cells in
// increasing index order (deterministic K/V order, so the result does not depend on atomic arrival). Two passes:
// kept cells per block of SPARSE_FA_SCAN_BLK, then each block adds the counts of the blocks before it and an in-group
// exclusive scan places its cells. *count = total kept (may exceed n_kv_g; slots beyond n_kv_g are not written).
static void sparse_fa_compact_mask_ordered(sycl::queue * stream,
                                           const sycl::half * __restrict__ mask,
                                           int32_t * __restrict__ indices,
                                           int32_t * __restrict__ count,
                                           int32_t * __restrict__ block_cnt,
                                           const int64_t n_kv,
                                           const int64_t n_kv_g,
                                           const int64_t n_q,
                                           const size_t  mask_s1) {
    const int64_t n_blk = (n_kv + SPARSE_FA_SCAN_BLK - 1) / SPARSE_FA_SCAN_BLK;
    const sycl::nd_range<1> range(sycl::range<1>((size_t) n_blk * SPARSE_FA_SCAN_WG), sycl::range<1>(SPARSE_FA_SCAN_WG));

    auto keep = [=](int64_t i) -> int {
        if (i >= n_kv) {
            return 0;
        }
        for (int64_t r = 0; r < n_q; ++r) {
            if (sycl::isfinite((float) mask[(size_t) r * mask_s1 + (size_t) i])) {
                return 1;
            }
        }
        return 0;
    };

    stream->parallel_for(range, [=](sycl::nd_item<1> item) {
        const int64_t base = (int64_t) item.get_group(0) * SPARSE_FA_SCAN_BLK + (int64_t) item.get_local_id(0) * SPARSE_FA_SCAN_PER;
        int c = 0;
        for (int j = 0; j < SPARSE_FA_SCAN_PER; ++j) {
            c += keep(base + j);
        }
        c = sycl::reduce_over_group(item.get_group(), c, sycl::plus<int>());
        if (item.get_local_id(0) == 0) {
            block_cnt[item.get_group(0)] = c;
        }
    });

    stream->parallel_for(range, [=](sycl::nd_item<1> item) {
        const int64_t g   = (int64_t) item.get_group(0);
        const int64_t lid = (int64_t) item.get_local_id(0);
        int off = 0;
        for (int64_t b = lid; b < g; b += SPARSE_FA_SCAN_WG) {
            off += block_cnt[b];
        }
        off = sycl::reduce_over_group(item.get_group(), off, sycl::plus<int>());

        const int64_t base = g * SPARSE_FA_SCAN_BLK + lid * SPARSE_FA_SCAN_PER;
        int flags[SPARSE_FA_SCAN_PER];
        int c = 0;
        for (int j = 0; j < SPARSE_FA_SCAN_PER; ++j) {
            flags[j] = keep(base + j);
            c += flags[j];
        }
        int pos = off + sycl::exclusive_scan_over_group(item.get_group(), c, sycl::plus<int>());
        for (int j = 0; j < SPARSE_FA_SCAN_PER; ++j) {
            if (flags[j]) {
                if (pos < (int) n_kv_g) {
                    indices[pos] = (int32_t) (base + j);
                }
                ++pos;
            }
        }
        if (g == n_blk - 1 && lid == SPARSE_FA_SCAN_WG - 1) {
            *count = pos;
        }
    });
}

bool ggml_sycl_fattn_can_gather_kv(const ggml_tensor * K, const ggml_tensor * V) {
    // nb[1] may stride over heads (interleaved cache); only ne[0] must be contiguous
    for (const ggml_tensor * t : { K, V }) {
        if (t->nb[0] != ggml_type_size(t->type) || ggml_row_size(t->type, t->ne[0]) % sizeof(uint32_t) != 0) {
            return false;
        }
    }
    return true;
}

// Rows along ne[0] are contiguous for every type used as a KV cache, so this is
// a plain byte copy and needs no per-type code.
void ggml_sycl_fattn_gather_rows(dpct::queue_ptr stream, const ggml_tensor * src, uint8_t * dst,
                                 const int32_t * rows, const int32_t * count, const int64_t n_rows, const int64_t n_slices) {
    const size_t row_size = ggml_row_size(src->type, src->ne[0]);
    GGML_ASSERT(row_size % sizeof(uint32_t) == 0);

    const size_t    words  = row_size / sizeof(uint32_t);
    const int64_t   n_head = src->ne[2];
    const size_t    nb1    = src->nb[1];
    const size_t    nb2    = src->nb[2];
    const uint8_t * data   = (const uint8_t *) src->data;

    // slices are looped over: taking slice and head from one flat index needs a 64-bit division per item
    stream->parallel_for(
        sycl::range<3>((size_t) n_head, (size_t) n_rows, words),
        [=](sycl::id<3> id) {
            const int64_t h    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];
            const bool    pad  = count && slot >= (int64_t) *count;

            for (int64_t s = 0; s < n_slices; ++s) {
                uint32_t *    dst_row = (uint32_t *) (dst + ((size_t) ((s * n_head + h) * n_rows + slot)) * row_size);
                const int32_t r       = pad ? -1 : rows[s * n_rows + slot];

                dst_row[w] = r < 0 ? 0 : ((const uint32_t *) (data + (size_t) r * nb1 + (size_t) h * nb2))[w];
            }
        });
}

ggml_tensor ggml_sycl_fattn_gathered_view(const ggml_tensor * t, void * data, const int64_t n_rows, const int64_t n_slices) {
    const size_t row_size = ggml_row_size(t->type, t->ne[0]);

    ggml_tensor res = *t;
    res.data      = data;
    res.ne[1]     = n_rows;
    res.ne[3]     = n_slices;
    res.nb[0]     = ggml_type_size(t->type);
    res.nb[1]     = row_size;
    res.nb[2]     = (size_t) n_rows * row_size;
    res.nb[3]     = (size_t) t->ne[2] * n_rows * row_size;
    res.view_src  = nullptr;
    res.view_offs = 0;
    return res;
}

static void sparse_fa_gather_mask(sycl::queue * stream,
                                  const sycl::half * __restrict__ mask,
                                  sycl::half * __restrict__ mask_g,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const int64_t n_kv_g,
                                  const int64_t n_rows,
                                  const size_t mask_s1) {
    stream->parallel_for(
        sycl::range<2>((size_t) n_rows, (size_t) n_kv_g),
        [=](sycl::id<2> id) {
            const int64_t r    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];

            sycl::half v = sycl::half(-INFINITY);
            if (slot < (int64_t) *count) {
                v = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
            }
            mask_g[(size_t) r * n_kv_g + slot] = v;
        });
}

static bool sparse_fa_applicable(const ggml_tensor * dst, int64_t & n_kv_g_out) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask || dst->src[5] != nullptr || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // single-token decode, or up to GGML_SYCL_SPARSE_FA_MAX_ROWS rows (MTP verify); prefill amortises the scan already
    const int64_t n_q      = Q->ne[1];
    const int64_t row_cap  = sparse_fa_max_rows() > 0 ? sparse_fa_max_rows() : 1;
    if (n_q < 1 || n_q > row_cap || mask->ne[1] < n_q) {
        return false;
    }
    if (K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1]) {
        return false;
    }
    if (K->ne[2] != V->ne[2]) {
        return false;
    }

    if (!ggml_sycl_fattn_can_gather_kv(K, V)) {
        return false;
    }

    // n_kv_max bounds every row, so the union of n_q rows holds at most n_q * n_kv_max cells
    const int64_t n_kv_g = GGML_PAD(n_q * (int64_t) n_kv_max + sparse_fa_margin(), SPARSE_FA_PAD);
    if (n_kv_g * SPARSE_FA_MIN_RATIO > K->ne[1]) {
        return false;
    }

    n_kv_g_out = n_kv_g;
    return true;
}

// GGML_SYCL_SPARSE_FA_PREFILL=1: prompt ubatches attend to the selected cells only. Off by default.
static bool sparse_fa_pp_on(void) {
    static const bool v = ggml_sycl_sparse_fa_pp_parse_on(std::getenv("GGML_SYCL_SPARSE_FA_PREFILL"));
    return v;
}

static int64_t sparse_fa_pp_min_kv(void) {
    static const int64_t v = ggml_sycl_sparse_fa_pp_parse_min_kv(std::getenv("GGML_SYCL_SPARSE_FA_PREFILL_MIN_KV"));
    return v;
}

// The ordered list of live cells of every tile. Two passes, as in sparse_fa_compact_mask_ordered.
static void sparse_fa_pp_compact(sycl::queue * stream,
                                 const sycl::half * __restrict__ mask,
                                 int32_t * __restrict__ indices,
                                 int32_t * __restrict__ tile_cnt,
                                 int32_t * __restrict__ blk_cnt,
                                 uint8_t * __restrict__ blk_bits,
                                 const int64_t n_kv,
                                 const int64_t n_q,
                                 const int64_t n_tiles,
                                 const int64_t n_blk,
                                 const size_t  mask_s1) {
    const sycl::nd_range<2> range(
        sycl::range<2>((size_t) n_tiles, (size_t) (n_blk * SPARSE_FA_PP_SCAN_WG)),
        sycl::range<2>(1, (size_t) SPARSE_FA_PP_SCAN_WG));

    stream->parallel_for(range, [=](sycl::nd_item<2> item) {
        const int64_t t    = (int64_t) item.get_group(0);
        const int64_t g    = (int64_t) item.get_group(1);
        const int64_t lid  = (int64_t) item.get_local_id(1);
        const int64_t q0   = t * SPARSE_FA_PP_BQ;
        const int64_t bq   = sycl::min(SPARSE_FA_PP_BQ, n_q - q0);
        const int64_t base = g * SPARSE_FA_PP_SCAN_BLK + lid * SPARSE_FA_PP_SCAN_PER;

        const uint32_t m = ggml_sycl_sparse_fa_pp_scan(base, n_kv, bq, [=](int64_t r, int64_t i) {
            return sycl::isfinite((float) mask[(size_t) (q0 + r) * mask_s1 + (size_t) i]) != 0;
        });
        blk_bits[(t * n_blk + g) * SPARSE_FA_PP_SCAN_WG + lid] = (uint8_t) m;
        const int c = sycl::reduce_over_group(item.get_group(), (int) sycl::popcount(m), sycl::plus<int>());
        if (lid == 0) {
            blk_cnt[t * n_blk + g] = c;
        }
    });

    stream->parallel_for(range, [=](sycl::nd_item<2> item) {
        const int64_t t   = (int64_t) item.get_group(0);
        const int64_t g   = (int64_t) item.get_group(1);
        const int64_t lid = (int64_t) item.get_local_id(1);

        int off = 0;
        for (int64_t b = lid; b < g; b += SPARSE_FA_PP_SCAN_WG) {
            off += blk_cnt[t * n_blk + b];
        }
        off = sycl::reduce_over_group(item.get_group(), off, sycl::plus<int>());

        const uint32_t m = blk_bits[(t * n_blk + g) * SPARSE_FA_PP_SCAN_WG + lid];
        int pos = off + sycl::exclusive_scan_over_group(item.get_group(), (int) sycl::popcount(m), sycl::plus<int>());

        const int64_t base = g * SPARSE_FA_PP_SCAN_BLK + lid * SPARSE_FA_PP_SCAN_PER;
        for (int j = 0; j < (int) SPARSE_FA_PP_SCAN_PER; ++j) {
            if (m & (1u << j)) {
                indices[t * n_kv + pos++] = (int32_t) (base + j);
            }
        }
        if (g == n_blk - 1 && lid == SPARSE_FA_PP_SCAN_WG - 1) {
            tile_cnt[t] = pos;
        }
    });
}

static bool sparse_fa_prefill(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    dpct::queue_ptr stream   = ctx.stream();

    if (!Q || !K || !mask ||
        !ggml_sycl_sparse_fa_pp_wanted(Q->ne[1], K->ne[1], ggml_get_op_params_i32(dst, 4), sparse_fa_max_rows(), sparse_fa_pp_min_kv()) ||
        !ggml_sycl_flash_attn_ext_sparse_esimd_supported(stream, dst)) {
        return false;
    }
    // the kernel is written for 16-wide XMX, the scan for groups of SPARSE_FA_PP_SCAN_WG
    if (!ggml_sycl_xmx_supports_arch(ggml_sycl_info().devices[ctx.device].hw_info.arch) ||
        stream->get_device().get_info<sycl::info::device::max_work_group_size>() < (size_t) SPARSE_FA_PP_SCAN_WG) {
        return false;
    }

    const int64_t n_q     = Q->ne[1];
    const int64_t n_kv    = K->ne[1];
    const size_t  mask_s1 = mask->nb[1] / sizeof(sycl::half);
    const auto    plan    = ggml_sycl_sparse_fa_pp_make_plan(n_q, n_kv);

    // the queue is in order: the next chunk and the next user of the pool run after these kernels
    ggml_sycl_pool_alloc<int32_t> idx_alloc (ctx.pool(), (size_t) (plan.chunk_tiles * n_kv));
    ggml_sycl_pool_alloc<int32_t> cnt_alloc (ctx.pool(), (size_t) plan.chunk_tiles);
    ggml_sycl_pool_alloc<int32_t> blk_alloc (ctx.pool(), (size_t) (plan.chunk_tiles * plan.n_blk));
    ggml_sycl_pool_alloc<uint8_t> bits_alloc(ctx.pool(), (size_t) (plan.chunk_tiles * plan.n_blk * SPARSE_FA_PP_SCAN_WG));

    for (int64_t t0 = 0; t0 < plan.n_tiles; t0 += plan.chunk_tiles) {
        const int64_t n_tiles   = std::min(plan.chunk_tiles, plan.n_tiles - t0);
        const int64_t q_off     = t0 * SPARSE_FA_PP_BQ;
        const int64_t n_q_chunk = std::min(n_tiles * SPARSE_FA_PP_BQ, n_q - q_off);

        sparse_fa_pp_compact(stream, (const sycl::half *) mask->data + (size_t) q_off * mask_s1,
                             idx_alloc.get(), cnt_alloc.get(), blk_alloc.get(), bits_alloc.get(),
                             n_kv, n_q_chunk, n_tiles, plan.n_blk, mask_s1);
        ggml_sycl_flash_attn_ext_sparse_esimd_launch(ctx, dst, idx_alloc.get(), cnt_alloc.get(), q_off, n_q_chunk, n_tiles);
    }
    return true;
}

// one stream: K, V and the mask have ne[3] == 1, and sparse_fa_applicable() has said yes
static void sparse_fa_run(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int64_t n_kv_g) {
    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_g);
    ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 1);
    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_g);

    int32_t *    d_idx  = idx_alloc.get();
    int32_t *    d_cnt  = cnt_alloc.get();
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    const int64_t n_q     = dst->src[0]->ne[1];
    const size_t  mask_s1 = mask->nb[1] / sizeof(sycl::half);

    ggml_sycl_pool_alloc<int32_t> blk_alloc;
    if (sparse_fa_max_rows() > 0) {
        blk_alloc.alloc(ctx.pool(), (size_t) ((n_kv + SPARSE_FA_SCAN_BLK - 1) / SPARSE_FA_SCAN_BLK));
        sparse_fa_compact_mask_ordered(stream, (const sycl::half *) mask->data,
                                       d_idx, d_cnt, blk_alloc.get(), n_kv, n_kv_g, n_q, mask_s1);
    } else {
        // reset with a kernel: on Level Zero a queue memset is not always ordered before the next kernel
        stream->single_task([=]() { *d_cnt = 0; });

        sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                               d_idx, d_cnt, n_kv, n_kv_g);
    }

    // shallow copies retargeted at the gathered buffers; kernels are unchanged
    ggml_tensor K_g = ggml_sycl_fattn_gathered_view(K, d_K, n_kv_g, 1);
    ggml_tensor V_g = ggml_sycl_fattn_gathered_view(V, d_V, n_kv_g, 1);

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_g;
    M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;   // avoid re-entering this path

    const bool use_fast_dpas = sparse_fa_fast() > 0 &&
                               ggml_sycl_flash_attn_ext_dpas_supported(ctx.device, &dst_g);
    const bool vec4_kv_ok = use_fast_dpas && k_row == v_row && (k_row % 16 == 0) &&
                            ((uintptr_t) K->data % 16 == 0) && ((uintptr_t) V->data % 16 == 0) &&
                            ((uintptr_t) d_K % 16 == 0) && ((uintptr_t) d_V % 16 == 0) &&
                            (K->nb[1] % 16 == 0) && (K->nb[2] % 16 == 0) &&
                            (V->nb[1] % 16 == 0) && (V->nb[2] % 16 == 0);

    if (vec4_kv_ok) {
        sparse_fa_gather_kv_vec4(stream, (const uint8_t *) K->data, (const uint8_t *) V->data,
                                 d_K, d_V, d_idx, d_cnt, k_row,
                                 K->nb[1], K->nb[2], V->nb[1], V->nb[2], n_kv_g, n_head_k);
        sparse_fa_gather_mask_active(stream, (const sycl::half *) mask->data, d_mask,
                                     d_idx, d_cnt, n_kv_g, n_rows_m, mask_s1);
    } else {
        ggml_sycl_fattn_gather_rows(stream, K, d_K, d_idx, d_cnt, n_kv_g, 1);
        ggml_sycl_fattn_gather_rows(stream, V, d_V, d_idx, d_cnt, n_kv_g, 1);
        sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask,
                              d_idx, d_cnt, n_kv_g, n_rows_m, mask_s1);
    }

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_cnt = 0;
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        fprintf(stderr, "[FA-SPARSE] n_q=%lld n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d fast=%d%s\n",
                (long long) n_q, (long long) n_kv, ggml_get_op_params_i32(dst, 4),
                (long long) n_kv_g, (int) h_cnt, (int) use_fast_dpas,
                h_cnt > (int32_t) n_kv_g ? "  OVERFLOW" : "");
    }

    if (use_fast_dpas) {
        ggml_sycl_flash_attn_ext_dpas(ctx, &dst_g, d_cnt);
    } else {
        ggml_sycl_flash_attn_ext(ctx, &dst_g);
    }
}

// Sequences with separate caches (--no-kv-unified) that generate in the same batch: each one is a slice along
// ne[3], with its own cache and its own mask, so its cells are gathered on their own.
struct sparse_fa_stream {
    ggml_tensor src[4];
    ggml_tensor dst;

    sparse_fa_stream(const ggml_tensor * node, const int64_t is) : dst(slice(node, is)) {
        for (int i = 0; i < 4; ++i) {
            src[i]     = slice(node->src[i], is);
            dst.src[i] = &src[i];
        }
    }

    // dst points into the object
    sparse_fa_stream(const sparse_fa_stream &)             = delete;
    sparse_fa_stream & operator=(const sparse_fa_stream &) = delete;

    static ggml_tensor slice(const ggml_tensor * t, const int64_t is) {
        ggml_tensor res = *t;
        res.data      = (char *) t->data + is * t->nb[3];
        res.ne[3]     = 1;
        res.view_src  = nullptr;
        res.view_offs = 0;
        return res;
    }
};

bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (!sparse_fa_enabled()) {
        return false;
    }

    if (sparse_fa_pp_on() && sparse_fa_prefill(ctx, dst)) {
        return true;
    }

    int64_t n_kv_g = 0;

    const int64_t n_stream = dst->ne[3];
    if (n_stream == 1) {
        if (!sparse_fa_applicable(dst, n_kv_g)) {
            return false;
        }
        sparse_fa_run(ctx, dst, n_kv_g);
        return true;
    }

    for (int i = 0; i < 4; ++i) {
        if (!dst->src[i] || dst->src[i]->ne[3] != n_stream) {
            return false;
        }
    }

    // the check looks at shapes only, which are the same for every stream
    const sparse_fa_stream first(dst, 0);
    if (!sparse_fa_applicable(&first.dst, n_kv_g)) {
        return false;
    }
    for (int64_t is = 0; is < n_stream; ++is) {
        sparse_fa_stream stream(dst, is);
        sparse_fa_run(ctx, &stream.dst, n_kv_g);
    }
    return true;
}
