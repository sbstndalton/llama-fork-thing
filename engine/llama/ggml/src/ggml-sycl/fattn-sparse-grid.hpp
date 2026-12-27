#ifndef GGML_SYCL_FATTN_SPARSE_GRID_HPP
#define GGML_SYCL_FATTN_SPARSE_GRID_HPP

#include <cstddef>
#include <cstdint>

// Exact ceil-multiple work-group grid for sparse_fa_gather_kv_vec4.
// Handles non-power-of-two wg_v / wg_s (e.g. q8_0 KV at D=256: row_size=272B -> vecs=17, wg_v=17, wg_s=15;
// D=512: row_size=544B -> vecs=34, wg_v=34, wg_s=7) without bitmask GGML_PAD truncation.
inline void ggml_sycl_sparse_fa_gather_kv_vec4_grid(size_t row_size, int64_t n_kv_g,
                                                    size_t & wg_s, size_t & wg_v,
                                                    size_t & n_s_pad, size_t & n_v_pad) {
    const size_t vecs = row_size / 16u;
    wg_v = vecs == 0u ? 1u : (vecs <= 64u ? vecs : 64u);
    wg_s = 256u / wg_v;
    if (wg_s == 0u) wg_s = 1u;
    const size_t n_kv_u = n_kv_g > 0 ? (size_t) n_kv_g : 1u;
    n_s_pad = ((n_kv_u + wg_s - 1u) / wg_s) * wg_s;
    n_v_pad = (((vecs > 0u ? vecs : 1u) + wg_v - 1u) / wg_v) * wg_v;
}

#endif // GGML_SYCL_FATTN_SPARSE_GRID_HPP
