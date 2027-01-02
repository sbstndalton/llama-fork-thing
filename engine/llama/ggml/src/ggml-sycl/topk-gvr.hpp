// SPDX-License-Identifier: MIT
#pragma once

// Clean-room Stateless Self-Sampling GVR Exact Top-K helpers (arXiv:2612.38217, CC BY 4.0).
// Pure C++17 with zero SYCL dependency so both the SYCL kernel (topk-radix.cpp) and the
// deterministic CPU parity suite (tests/test-topk-gvr.cpp) share identical arithmetic.
//
// Guarantees:
//   - Strictly bit-exact unordered Top-K set equality against plain float '>' ordering
//     (-0.0f folded onto +0.0f; +NaN keys above +inf, -NaN below -inf).
//   - Single streaming row pass whenever exact sufficiency invariants hold; automatic
//     exact multi-pass radix fallback otherwise.
//   - Opt-in runtime flag GGML_SYCL_TOP_K_GVR defaults to OFF.

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

static constexpr int     TOPK_GVR_SAMPLE_SIZE       = 1024;
static constexpr int     TOPK_GVR_BINS              = 256;
static constexpr int     TOPK_GVR_INNER_BINS        = 254;
static constexpr float   TOPK_GVR_Z_OUTER           = 3.6f;
static constexpr float   TOPK_GVR_Z_INNER           = 1.65f;
static constexpr int64_t TOPK_GVR_MIN_COLS          = 16384;
static constexpr int     TOPK_GVR_MIN_K             = 16;
static constexpr int64_t TOPK_GVR_MAX_SCRATCH_BYTES = 64ll * 1024ll * 1024ll;

struct topk_gvr_window {
    uint32_t lo_outer;
    uint32_t lo_inner;
    uint32_t hi_inner;
    uint32_t hi_outer;
    uint64_t inner_inv_scale;
    bool     has_admit;
};

struct topk_gvr_stats {
    bool    used_fallback;
    int64_t admit_count;
    int64_t cand_count;
    int64_t crossing_bin_count;
    int     pivot_bin;
};

// Strict opt-in boolean env flag parser. Default OFF (false) for nullptr, empty,
// "0", "false", "no", "off", or any unrecognized value.
static inline bool topk_gvr_parse_bool_flag(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    auto eq_ci = [](const char * a, const char * b) -> bool {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(val, "1") || eq_ci(val, "true") || eq_ci(val, "yes") || eq_ci(val, "on");
}

// Order-preserving unsigned 32-bit key: a > b iff topk_gvr_key(a) > topk_gvr_key(b).
// Uses std::memcpy to remain portable and safe under fast-math optimizations.
static inline uint32_t topk_gvr_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Stratified sample index evenly spanning [0, ncols). Distinct for sample_count <= ncols.
static inline int64_t topk_gvr_sample_index(int64_t ncols, int sample_idx, int sample_count) {
    return (static_cast<int64_t>(sample_idx) * ncols) / static_cast<int64_t>(sample_count);
}

static inline uint64_t topk_gvr_inner_inv_scale(uint32_t lo_inner, uint32_t hi_inner) {
    if (hi_inner <= lo_inner) {
        return 0u;
    }
    const uint64_t span = static_cast<uint64_t>(hi_inner - lo_inner);
    return (static_cast<uint64_t>(TOPK_GVR_INNER_BINS) << 32) / span;
}

// Compute split outer/inner window thresholds from sample_count keys sorted DESCENDING.
static inline topk_gvr_window topk_gvr_compute_window(
    const uint32_t * sorted_desc,
    int              sample_count,
    int64_t          ncols,
    int              k
) {
    topk_gvr_window w{};
    if (sample_count <= 0 || ncols <= 0 || k <= 0) {
        w.lo_outer        = 0u;
        w.lo_inner        = 0u;
        w.hi_inner        = 0u;
        w.hi_outer        = 0xFFFFFFFFu;
        w.inner_inv_scale = 0u;
        w.has_admit       = false;
        return w;
    }

    const float nc_f  = static_cast<float>(ncols);
    const float k_f   = static_cast<float>(k);
    const float s_f   = static_cast<float>(sample_count);
    const float q     = k_f / nc_f;
    const float mu    = (s_f * k_f) / nc_f;
    const float var   = mu * (1.0f - q);
#if defined(__SYCL_DEVICE_ONLY__)
    const float sigma = sycl::max(1.0f, sycl::sqrt(var > 0.0f ? var : 0.0f));

    const float hi_outer_r = sycl::floor(mu - TOPK_GVR_Z_OUTER * sigma) - 1.0f;
    const float lo_outer_r = sycl::ceil(mu + TOPK_GVR_Z_OUTER * sigma) + 1.0f;
    const float hi_inner_r = sycl::floor(mu - TOPK_GVR_Z_INNER * sigma);
    const float lo_inner_r = sycl::ceil(mu + TOPK_GVR_Z_INNER * sigma);
#else
    const float sigma = std::max(1.0f, std::sqrt(var > 0.0f ? var : 0.0f));

    const float hi_outer_r = std::floor(mu - TOPK_GVR_Z_OUTER * sigma) - 1.0f;
    const float lo_outer_r = std::ceil(mu + TOPK_GVR_Z_OUTER * sigma) + 1.0f;
    const float hi_inner_r = std::floor(mu - TOPK_GVR_Z_INNER * sigma);
    const float lo_inner_r = std::ceil(mu + TOPK_GVR_Z_INNER * sigma);
#endif

    auto clamp_idx = [sample_count](float r) -> int {
        if (r < 0.0f) {
            return 0;
        }
        if (r >= static_cast<float>(sample_count)) {
            return sample_count - 1;
        }
        return static_cast<int>(r);
    };

    if (hi_outer_r >= 0.0f) {
        const int r_ho = clamp_idx(hi_outer_r);
        w.hi_outer  = sorted_desc[r_ho];
        w.has_admit = true;
    } else {
        w.hi_outer  = 0xFFFFFFFFu;
        w.has_admit = false;
    }

    if (lo_outer_r <= static_cast<float>(sample_count - 1)) {
        const int r_lo = clamp_idx(lo_outer_r);
        w.lo_outer = sorted_desc[r_lo];
    } else {
        w.lo_outer = 0u;
    }

    w.lo_inner = std::max(w.lo_outer, sorted_desc[clamp_idx(lo_inner_r)]);
    w.hi_inner = std::max(w.lo_inner, sorted_desc[clamp_idx(hi_inner_r)]);
    if (w.has_admit) {
        w.hi_inner = std::min(w.hi_inner, w.hi_outer);
        w.lo_inner = std::min(w.lo_inner, w.hi_inner);
    }

    w.inner_inv_scale = topk_gvr_inner_inv_scale(w.lo_inner, w.hi_inner);
    return w;
}

// Map a key known to be a candidate (w.lo_outer <= key and !(w.has_admit && key >= w.hi_outer))
// to its ascending histogram bin in [0, 255]:
//   bin 0      : lower guard [lo_outer, lo_inner)
//   bins 1..254: focused inner window [lo_inner, hi_inner)
//   bin 255    : upper guard [hi_inner, hi_outer) (or [hi_inner, +inf] when !has_admit)
static inline int topk_gvr_bin_of_key(uint32_t key, const topk_gvr_window & w) {
    if (key < w.lo_inner) {
        return 0;
    }
    if (key >= w.hi_inner) {
        return TOPK_GVR_BINS - 1;
    }
    // Guaranteed: lo_inner <= key < hi_inner, so span = hi_inner - lo_inner >= 1 and off < span.
    // Since inner_inv_scale = floor((254 * 2^32) / span), (off * inner_inv_scale) < 254 * 2^32 < 2^40,
    // never overflows uint64_t, and the shifted result is strictly monotonic in [0, 253].
    const uint64_t off = static_cast<uint64_t>(key - w.lo_inner);
    const uint32_t b   = static_cast<uint32_t>((off * w.inner_inv_scale) >> 32);
    return 1 + static_cast<int>(b);
}

// Classify any key:
//   -2 : reject (strictly below lo_outer)
//   -1 : admit  (guaranteed in top-k: w.has_admit && key >= w.hi_outer)
//   0..255 : candidate bin
static inline int topk_gvr_classify(uint32_t key, const topk_gvr_window & w) {
    if (w.has_admit && key >= w.hi_outer) {
        return -1;
    }
    if (key < w.lo_outer) {
        return -2;
    }
    return topk_gvr_bin_of_key(key, w);
}

static inline int64_t topk_gvr_cand_cap(int64_t ncols, int k) {
    const int64_t desired = std::max<int64_t>(8ll * static_cast<int64_t>(k), 16384ll);
    return std::min<int64_t>(ncols, desired);
}

static inline bool topk_gvr_should_dispatch(int64_t ncols, int64_t nrows, int k) {
    if (nrows <= 0 || k < TOPK_GVR_MIN_K || ncols < TOPK_GVR_MIN_COLS || ncols > INT32_MAX || k >= ncols) {
        return false;
    }
    const int64_t cap = topk_gvr_cand_cap(ncols, k);
    const uint64_t entry_bytes = sizeof(uint32_t) + sizeof(int32_t);
    const uint64_t per_row_bytes = static_cast<uint64_t>(cap) * entry_bytes;
    return per_row_bytes > 0u &&
           static_cast<uint64_t>(nrows) <= static_cast<uint64_t>(TOPK_GVR_MAX_SCRATCH_BYTES) / per_row_bytes;
}

// In-place descending bitonic sort for power-of-two sample counts (matches SYCL kernel order).
static inline void topk_gvr_bitonic_sort_desc(uint32_t * sample, int count) {
    for (int size = 2; size <= count; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = 0; i < (count >> 1); ++i) {
                const int lo = ((i & ~(stride - 1)) << 1) | (i & (stride - 1));
                const int hi = lo | stride;
                const bool want_desc = ((lo & size) == 0);
                const uint32_t a = sample[lo];
                const uint32_t b = sample[hi];
                if (want_desc ? (a < b) : (a > b)) {
                    sample[lo] = b;
                    sample[hi] = a;
                }
            }
        }
    }
}

// Exact 4-pass MSB-first 8-bit radix selection over a key array (reference & fallback).
static inline void topk_gvr_radix_select_keys_cpu(
    const uint32_t * keys,
    const int32_t *  idxs, // nullable: if null, index is column position i
    int64_t          n,
    int              k,
    int32_t *        dst_idx
) {
    uint32_t prefix = 0u;
    uint32_t mask   = 0u;
    uint32_t need   = static_cast<uint32_t>(k);

    uint32_t hist[TOPK_GVR_BINS];
    for (int shift = 24; shift >= 0; shift -= 8) {
        std::memset(hist, 0, sizeof(hist));
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t key = keys[i];
            if ((key & mask) == prefix) {
                ++hist[(key >> shift) & 0xFFu];
            }
        }
        uint32_t cum = 0u;
        uint32_t digit = 0u;
        uint32_t bucket_cnt = 0u;
        for (int b = TOPK_GVR_BINS - 1; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (cum + c >= need) {
                digit      = static_cast<uint32_t>(b);
                bucket_cnt = c;
                need      -= cum;
                break;
            }
            cum += c;
        }
        prefix |= (digit << shift);
        mask   |= (0xFFu << shift);
        if (bucket_cnt == need) {
            break;
        }
    }

    const uint32_t base_eq = static_cast<uint32_t>(k) - need;
    uint32_t cnt_gt = 0u;
    uint32_t cnt_eq = 0u;
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t kp = keys[i] & mask;
        const int32_t  id = idxs ? idxs[i] : static_cast<int32_t>(i);
        if (kp > prefix) {
            dst_idx[cnt_gt++] = id;
        } else if (kp == prefix && cnt_eq < need) {
            dst_idx[base_eq + cnt_eq++] = id;
        }
    }
}

// Host execution of the exact Self-Sampling GVR algorithm matching the SYCL kernel.
// cand_cap_override > 0 lets unit tests deterministically force overflow fallback.
static inline topk_gvr_stats topk_gvr_select_row_cpu(
    const float * src,
    int32_t *     dst_idx,
    int64_t       ncols,
    int           k,
    int64_t       cand_cap_override = 0
) {
    topk_gvr_stats st{};
    if (k <= 0 || ncols <= 0) {
        return st;
    }
    if (k >= ncols) {
        for (int64_t i = 0; i < ncols; ++i) {
            dst_idx[i] = static_cast<int32_t>(i);
        }
        st.admit_count = ncols;
        return st;
    }

    const int sample_n = (ncols >= TOPK_GVR_SAMPLE_SIZE) ? TOPK_GVR_SAMPLE_SIZE : static_cast<int>(ncols);
    uint32_t sample[TOPK_GVR_SAMPLE_SIZE];
    for (int i = 0; i < sample_n; ++i) {
        sample[i] = topk_gvr_key(src[topk_gvr_sample_index(ncols, i, sample_n)]);
    }
    if (sample_n == TOPK_GVR_SAMPLE_SIZE) {
        topk_gvr_bitonic_sort_desc(sample, sample_n);
    } else {
        std::sort(sample, sample + sample_n, std::greater<uint32_t>());
    }

    const topk_gvr_window win = topk_gvr_compute_window(sample, sample_n, ncols, k);
    const int64_t cand_cap = (cand_cap_override > 0) ? cand_cap_override : topk_gvr_cand_cap(ncols, k);

    std::vector<uint32_t> cand_keys;
    std::vector<int32_t>  cand_idxs;
    cand_keys.reserve(static_cast<size_t>(std::min<int64_t>(cand_cap, 65536)));
    cand_idxs.reserve(static_cast<size_t>(std::min<int64_t>(cand_cap, 65536)));

    uint32_t hist[TOPK_GVR_BINS];
    std::memset(hist, 0, sizeof(hist));
    int64_t cnt_admit = 0;
    int64_t cnt_cand  = 0;

    for (int64_t col = 0; col < ncols; ++col) {
        const uint32_t key = topk_gvr_key(src[col]);
        const int cls = topk_gvr_classify(key, win);
        if (cls == -1) {
            if (cnt_admit < k) {
                dst_idx[cnt_admit] = static_cast<int32_t>(col);
            }
            ++cnt_admit;
        } else if (cls >= 0) {
            ++hist[cls];
            if (cnt_cand < cand_cap) {
                cand_keys.push_back(key);
                cand_idxs.push_back(static_cast<int32_t>(col));
            }
            ++cnt_cand;
        }
    }

    st.admit_count = cnt_admit;
    st.cand_count  = cnt_cand;

    if (cnt_admit > k || (cnt_admit < k && (cnt_cand > cand_cap || cnt_cand < k - cnt_admit))) {
        st.used_fallback = true;
        std::vector<uint32_t> all_keys(static_cast<size_t>(ncols));
        for (int64_t col = 0; col < ncols; ++col) {
            all_keys[static_cast<size_t>(col)] = topk_gvr_key(src[col]);
        }
        topk_gvr_radix_select_keys_cpu(all_keys.data(), nullptr, ncols, k, dst_idx);
        return st;
    }

    if (cnt_admit == k) {
        return st;
    }

    uint32_t need_total = static_cast<uint32_t>(k - cnt_admit);
    uint32_t cum_above = 0u;
    int      pivot_bin = 0;
    uint32_t need_in_bin = 0u;
    for (int b = TOPK_GVR_BINS - 1; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (cum_above + c >= need_total) {
            pivot_bin   = b;
            need_in_bin = need_total - cum_above;
            break;
        }
        cum_above += c;
    }

    st.pivot_bin          = pivot_bin;
    st.crossing_bin_count = static_cast<int64_t>(hist[pivot_bin]);

    int64_t out_gt = cnt_admit;
    std::vector<uint32_t> bin_keys;
    std::vector<int32_t>  bin_idxs;
    bin_keys.reserve(hist[pivot_bin]);
    bin_idxs.reserve(hist[pivot_bin]);

    for (int64_t i = 0; i < cnt_cand; ++i) {
        const uint32_t key = cand_keys[static_cast<size_t>(i)];
        const int b = topk_gvr_bin_of_key(key, win);
        if (b > pivot_bin) {
            dst_idx[out_gt++] = cand_idxs[static_cast<size_t>(i)];
        } else if (b == pivot_bin) {
            bin_keys.push_back(key);
            bin_idxs.push_back(cand_idxs[static_cast<size_t>(i)]);
        }
    }

    if (bin_keys.size() == static_cast<size_t>(need_in_bin)) {
        for (size_t i = 0; i < bin_idxs.size(); ++i) {
            dst_idx[out_gt + static_cast<int64_t>(i)] = bin_idxs[i];
        }
    } else {
        topk_gvr_radix_select_keys_cpu(
            bin_keys.data(),
            bin_idxs.data(),
            static_cast<int64_t>(bin_keys.size()),
            static_cast<int>(need_in_bin),
            dst_idx + out_gt);
    }

    return st;
}
