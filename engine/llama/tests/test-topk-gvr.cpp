// SPDX-License-Identifier: MIT
// Deterministic unit & bit-exact parity tests for Stateless Self-Sampling GVR Exact Top-K
// (ggml/src/ggml-sycl/topk-gvr.hpp).

#include "topk-gvr.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_fails;                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
        }                                                                             \
    } while (0)

// Exact reference comparator matching topk_gvr_key().
static void verify_exact_topk(
    const float *   src,
    const int32_t * got,
    int64_t         ncols,
    int             k,
    const char *    label
) {
    std::vector<uint32_t> all_keys(static_cast<size_t>(ncols));
    for (int64_t i = 0; i < ncols; ++i) {
        all_keys[static_cast<size_t>(i)] = topk_gvr_key(src[i]);
    }

    // Reference 1: nth_element exact k-th largest key.
    std::vector<uint32_t> sorted_keys = all_keys;
    std::nth_element(sorted_keys.begin(), sorted_keys.begin() + (k - 1), sorted_keys.end(), std::greater<uint32_t>());
    const uint32_t pivot = sorted_keys[static_cast<size_t>(k - 1)];

    int64_t ref_gt = 0;
    for (int64_t i = 0; i < ncols; ++i) {
        if (all_keys[static_cast<size_t>(i)] > pivot) {
            ++ref_gt;
        }
    }
    const int64_t ref_eq = static_cast<int64_t>(k) - ref_gt;

    // Validate output: distinct indices in [0, ncols), exact count of > pivot and == pivot.
    std::vector<uint8_t> seen(static_cast<size_t>(ncols), 0u);
    int64_t got_gt = 0;
    int64_t got_eq = 0;
    bool bounds_ok = true;
    bool unique_ok = true;
    bool no_below  = true;

    for (int i = 0; i < k; ++i) {
        const int32_t idx = got[i];
        if (idx < 0 || idx >= ncols) {
            bounds_ok = false;
            continue;
        }
        if (seen[static_cast<size_t>(idx)]) {
            unique_ok = false;
            continue;
        }
        seen[static_cast<size_t>(idx)] = 1u;
        const uint32_t kv = all_keys[static_cast<size_t>(idx)];
        if (kv > pivot) {
            ++got_gt;
        } else if (kv == pivot) {
            ++got_eq;
        } else {
            no_below = false;
        }
    }

    CHECK(bounds_ok, label);
    CHECK(unique_ok, label);
    CHECK(no_below, label);
    CHECK(got_gt == ref_gt, label);
    CHECK(got_eq == ref_eq, label);

    // Reference 2: exact 4-pass radix key match (with full bounds/uniqueness/threshold checks).
    std::vector<int32_t> radix_out(static_cast<size_t>(k), -1);
    topk_gvr_radix_select_keys_cpu(all_keys.data(), nullptr, ncols, k, radix_out.data());
    std::vector<uint8_t> r_seen(static_cast<size_t>(ncols), 0u);
    int64_t r_gt = 0;
    int64_t r_eq = 0;
    bool r_bounds_ok = true;
    bool r_unique_ok = true;
    bool r_no_below  = true;
    for (int i = 0; i < k; ++i) {
        const int32_t idx = radix_out[static_cast<size_t>(i)];
        if (idx < 0 || idx >= ncols) {
            r_bounds_ok = false;
            continue;
        }
        if (r_seen[static_cast<size_t>(idx)]) {
            r_unique_ok = false;
            continue;
        }
        r_seen[static_cast<size_t>(idx)] = 1u;
        const uint32_t kv = all_keys[static_cast<size_t>(idx)];
        if (kv > pivot) {
            ++r_gt;
        } else if (kv == pivot) {
            ++r_eq;
        } else {
            r_no_below = false;
        }
    }
    CHECK(r_bounds_ok && r_unique_ok && r_no_below && r_gt == got_gt && r_eq == got_eq, label);
}

static void test_flag_parser_default_off() {
    CHECK(!topk_gvr_parse_bool_flag(nullptr), "flag nullptr must be OFF");
    CHECK(!topk_gvr_parse_bool_flag(""), "flag empty must be OFF");
    CHECK(!topk_gvr_parse_bool_flag("0"), "flag '0' must be OFF");
    CHECK(!topk_gvr_parse_bool_flag("false"), "flag 'false' must be OFF");
    CHECK(!topk_gvr_parse_bool_flag("FALSE"), "flag 'FALSE' must be OFF");
    CHECK(!topk_gvr_parse_bool_flag("off"), "flag 'off' must be OFF");
    CHECK(!topk_gvr_parse_bool_flag("no"), "flag 'no' must be OFF");
    CHECK(!topk_gvr_parse_bool_flag("2"), "flag '2' must be OFF");
    CHECK(!topk_gvr_parse_bool_flag("maybe"), "flag 'maybe' must be OFF");
    CHECK(topk_gvr_parse_bool_flag("1"), "flag '1' must be ON");
    CHECK(topk_gvr_parse_bool_flag("true"), "flag 'true' must be ON");
    CHECK(topk_gvr_parse_bool_flag("TRUE"), "flag 'TRUE' must be ON");
    CHECK(topk_gvr_parse_bool_flag("Yes"), "flag 'Yes' must be ON");
    CHECK(topk_gvr_parse_bool_flag("on"), "flag 'on' must be ON");

    // Verify unset environment keeps GVR flag OFF and dispatch guard behaves correctly.
    CHECK(!topk_gvr_parse_bool_flag(std::getenv("GGML_SYCL_TOP_K_GVR")), "unset env must be OFF");
    CHECK(!topk_gvr_should_dispatch(1024, 1, 64), "small ncols skips GVR");
    CHECK(!topk_gvr_should_dispatch(131072, 1, 8), "small k skips GVR");
    CHECK(!topk_gvr_should_dispatch(131072, 1, 131072), "k == ncols skips GVR");
    CHECK(topk_gvr_should_dispatch(131072, 1, 2048), "QSA 131K k=2048 enables GVR");
    CHECK(topk_gvr_should_dispatch(248320, 1, 64), "vocab 248K k=64 enables GVR");
    CHECK(!topk_gvr_should_dispatch(131072, 1024, 2048), "huge nrows respects scratch cap");
}

static void test_key_ordering() {
    const float neg_nan = -std::numeric_limits<float>::quiet_NaN();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf =  std::numeric_limits<float>::infinity();
    const float pos_nan =  std::numeric_limits<float>::quiet_NaN();
    const float neg_zero = -0.0f;
    const float pos_zero = +0.0f;
    const float sub_neg = -std::numeric_limits<float>::denorm_min();
    const float sub_pos =  std::numeric_limits<float>::denorm_min();

    CHECK(topk_gvr_key(neg_zero) == topk_gvr_key(pos_zero), "-0.0f folds to +0.0f");
    CHECK(topk_gvr_key(neg_nan) < topk_gvr_key(neg_inf), "-NaN < -inf");
    CHECK(topk_gvr_key(neg_inf) < topk_gvr_key(-1.0e30f), "-inf < -1e30");
    CHECK(topk_gvr_key(-1.0e30f) < topk_gvr_key(-1.0f), "-1e30 < -1");
    CHECK(topk_gvr_key(-1.0f) < topk_gvr_key(sub_neg), "-1 < -denorm_min");
    CHECK(topk_gvr_key(sub_neg) < topk_gvr_key(pos_zero), "-denorm_min < 0");
    CHECK(topk_gvr_key(pos_zero) < topk_gvr_key(sub_pos), "0 < +denorm_min");
    CHECK(topk_gvr_key(sub_pos) < topk_gvr_key(1.0f), "+denorm_min < 1");
    CHECK(topk_gvr_key(1.0f) < topk_gvr_key(1.0e30f), "1 < 1e30");
    CHECK(topk_gvr_key(1.0e30f) < topk_gvr_key(pos_inf), "1e30 < +inf");
    CHECK(topk_gvr_key(pos_inf) < topk_gvr_key(pos_nan), "+inf < +NaN");
}

static void test_bitonic_sort_and_bins() {
    std::mt19937 rng(42u);
    std::vector<uint32_t> vals(TOPK_GVR_SAMPLE_SIZE);
    for (int i = 0; i < TOPK_GVR_SAMPLE_SIZE; ++i) {
        vals[static_cast<size_t>(i)] = rng();
    }
    std::vector<uint32_t> expected = vals;
    std::sort(expected.begin(), expected.end(), std::greater<uint32_t>());
    topk_gvr_bitonic_sort_desc(vals.data(), TOPK_GVR_SAMPLE_SIZE);
    CHECK(vals == expected, "bitonic sort descending exact match");

    // Monotonicity and range of bin mapping across full uint32 span.
    topk_gvr_window w{};
    w.lo_outer = 100u;
    w.lo_inner = 1000u;
    w.hi_inner = 100000u;
    w.hi_outer = 200000u;
    w.has_admit = true;
    w.inner_inv_scale = topk_gvr_inner_inv_scale(w.lo_inner, w.hi_inner);

    CHECK(topk_gvr_classify(99u, w) == -2, "below lo_outer rejected");
    CHECK(topk_gvr_classify(100u, w) == 0, "at lo_outer -> bin 0");
    CHECK(topk_gvr_classify(999u, w) == 0, "below lo_inner -> bin 0");
    CHECK(topk_gvr_classify(1000u, w) == 1, "at lo_inner -> bin 1");
    CHECK(topk_gvr_classify(99999u, w) == 254, "hi_inner-1 -> bin 254");
    CHECK(topk_gvr_classify(100000u, w) == 255, "at hi_inner -> bin 255");
    CHECK(topk_gvr_classify(199999u, w) == 255, "hi_outer-1 -> bin 255");
    CHECK(topk_gvr_classify(200000u, w) == -1, "at hi_outer -> admit");

    int prev_b = 0;
    bool mono = true;
    for (uint32_t k = 1000u; k < 100000u; k += 17u) {
        const int b = topk_gvr_bin_of_key(k, w);
        if (b < 1 || b > 254 || b < prev_b) {
            mono = false;
            break;
        }
        prev_b = b;
    }
    CHECK(mono, "focused bins strictly in [1,254] and monotonic");

    // Full-range span check (no uint64_t overflow at span == 0xFFFFFFFFu).
    topk_gvr_window full{};
    full.lo_outer = 0u;
    full.lo_inner = 0u;
    full.hi_inner = 0xFFFFFFFFu;
    full.hi_outer = 0xFFFFFFFFu;
    full.has_admit = false;
    full.inner_inv_scale = topk_gvr_inner_inv_scale(full.lo_inner, full.hi_inner);
    CHECK(topk_gvr_classify(0xFFFFFFFFu, full) == 255, "max key without admit -> bin 255");
    CHECK(topk_gvr_bin_of_key(0u, full) == 1, "min key full span -> bin 1");
    CHECK(topk_gvr_bin_of_key(0xFFFFFFFEu, full) == 254, "near-max key full span -> bin 254");
}

static void test_edge_cases() {
    // 1. Small row (< SAMPLE_SIZE) and k == 1, k == ncols.
    {
        const int64_t n = 257;
        std::vector<float> row(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            row[static_cast<size_t>(i)] = static_cast<float>((i * 73) % n) - 100.0f;
        }
        std::vector<int32_t> out(static_cast<size_t>(n));
        topk_gvr_select_row_cpu(row.data(), out.data(), n, 1);
        verify_exact_topk(row.data(), out.data(), n, 1, "edge small k=1");

        topk_gvr_select_row_cpu(row.data(), out.data(), n, static_cast<int>(n));
        verify_exact_topk(row.data(), out.data(), n, static_cast<int>(n), "edge small k=N");
    }

    // 2. All-equal 131K row.
    {
        const int64_t n = 131072;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n), 3.14159f);
        std::vector<int32_t> out(static_cast<size_t>(k));
        topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
        verify_exact_topk(row.data(), out.data(), n, k, "edge all-equal 131K");
    }

    // 3. Signed zeros mix (-0.0f / +0.0f) with NaN / +-inf.
    {
        const int64_t n = 16384;
        const int k = 512;
        std::vector<float> row(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            if (i % 10 == 0) {
                row[static_cast<size_t>(i)] = -0.0f;
            } else if (i % 10 == 1) {
                row[static_cast<size_t>(i)] = +0.0f;
            } else if (i == 77) {
                row[static_cast<size_t>(i)] = std::numeric_limits<float>::infinity();
            } else if (i == 88) {
                row[static_cast<size_t>(i)] = -std::numeric_limits<float>::infinity();
            } else if (i == 99) {
                row[static_cast<size_t>(i)] = std::numeric_limits<float>::quiet_NaN();
            } else if (i == 111) {
                row[static_cast<size_t>(i)] = -std::numeric_limits<float>::quiet_NaN();
            } else {
                row[static_cast<size_t>(i)] = -1.0f;
            }
        }
        std::vector<int32_t> out(static_cast<size_t>(k));
        topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
        verify_exact_topk(row.data(), out.data(), n, k, "edge signed-zero NaN inf");
    }

    // 4. 50% and 95% -inf causal masks.
    for (int pct : {50, 95}) {
        const int64_t n = 32768;
        const int k = 2048;
        const int64_t masked = (n * pct) / 100;
        std::vector<float> row(static_cast<size_t>(n), -std::numeric_limits<float>::infinity());
        std::mt19937 rng(static_cast<uint32_t>(1000 + pct));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int64_t i = masked; i < n; ++i) {
            row[static_cast<size_t>(i)] = dist(rng);
        }
        std::vector<int32_t> out(static_cast<size_t>(k));
        topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
        verify_exact_topk(row.data(), out.data(), n, k, pct == 50 ? "edge mask 50%" : "edge mask 95%");
    }

    // 5a. Deterministic cnt_admit > k fallback proof (all-zero sample sets hi_outer == 0.0f).
    {
        const int64_t n = 65536;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n), 0.0f);
        int placed = 0;
        for (int64_t i = 1; i < n && placed < 3000; ++i) {
            if ((i % 64) != 0) {
                row[static_cast<size_t>(i)] = 100.0f + static_cast<float>(placed) * 0.01f;
                ++placed;
            }
        }
        std::vector<int32_t> out(static_cast<size_t>(k));
        const topk_gvr_stats st = topk_gvr_select_row_cpu(row.data(), out.data(), n, k, /*cand_cap_override=*/128);
        CHECK(st.used_fallback && st.admit_count > k, "cnt_admit > k must trigger exact fallback");
        verify_exact_topk(row.data(), out.data(), n, k, "edge admit overflow fallback");
    }

    // 5b. Deterministic cnt_cand > cand_cap overflow fallback proof (Gaussian row, tiny cand_cap).
    {
        const int64_t n = 65536;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n));
        std::mt19937 rng(777u);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int64_t i = 0; i < n; ++i) {
            row[static_cast<size_t>(i)] = dist(rng);
        }
        std::vector<int32_t> out(static_cast<size_t>(k));
        const topk_gvr_stats st = topk_gvr_select_row_cpu(row.data(), out.data(), n, k, /*cand_cap_override=*/128);
        CHECK(st.used_fallback && st.admit_count <= k && st.cand_count > 128,
              "cnt_cand > cand_cap must trigger exact fallback");
        verify_exact_topk(row.data(), out.data(), n, k, "edge cand buffer overflow fallback");
    }

    // 5c. Deterministic cnt_admit + cnt_cand < k underflow fallback proof.
    {
        const int64_t n = 65536;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n), -10.0f);
        // Place 1000 values strictly at stride-64 sample positions so sample[0..999] = 100.0f,
        // forcing lo_outer = 100.0f and leaving only 1000 < k elements >= lo_outer.
        for (int64_t i = 0; i < 1000; ++i) {
            row[static_cast<size_t>(i * 64)] = 100.0f;
        }
        std::vector<int32_t> out(static_cast<size_t>(k));
        const topk_gvr_stats st = topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
        CHECK(st.used_fallback && st.admit_count + st.cand_count < k,
              "cnt_admit + cnt_cand < k must trigger exact fallback");
        verify_exact_topk(row.data(), out.data(), n, k, "edge cand underflow fallback");
    }

    // 5d. Exact early-exit when cnt_admit == k.
    {
        const int64_t n = 65536;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n), -10.0f);
        // 2048 winners at 100.0f cover every stride-32 index (including 512+ sample slots),
        // setting hi_outer = 100.0f with admit_count == k exactly.
        for (int64_t i = 0; i < k; ++i) {
            row[static_cast<size_t>(i * 32)] = 100.0f;
        }
        std::vector<int32_t> out(static_cast<size_t>(k));
        const topk_gvr_stats st = topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
        CHECK(!st.used_fallback && st.admit_count == k, "cnt_admit == k exact early-exit");
        verify_exact_topk(row.data(), out.data(), n, k, "edge exact admit == k");
    }

    // 5e. Minimum dispatch shape (ncols = 16384, k = 16) and k = ncols - 1 (lo_outer == 0).
    {
        std::mt19937 rng(888u);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> min_row(16384);
        for (float & v : min_row) {
            v = dist(rng);
        }
        std::vector<int32_t> min_out(16);
        topk_gvr_select_row_cpu(min_row.data(), min_out.data(), 16384, 16);
        verify_exact_topk(min_row.data(), min_out.data(), 16384, 16, "edge min dispatch 16384 k=16");

        std::vector<int32_t> near_full(16383);
        topk_gvr_select_row_cpu(min_row.data(), near_full.data(), 16384, 16383);
        verify_exact_topk(min_row.data(), near_full.data(), 16384, 16383, "edge k == ncols - 1");
    }
}

static void fill_qsa_row(std::vector<float> & row, uint32_t seed) {
    const int64_t n = static_cast<int64_t>(row.size());
    std::mt19937 rng(seed);
    std::normal_distribution<float> base(0.0f, 1.0f);
    for (int64_t i = 0; i < n; ++i) {
        // Heavy-tailed sparse-attention profile: background + mild recency + periodic sinks.
        float v = base(rng);
        if (i < 64) {
            v += 5.0f;
        }
        if (i >= n - 512) {
            v += 3.0f;
        }
        if ((i % 256) == 13) {
            v += 2.5f;
        }
        row[static_cast<size_t>(i)] = v;
    }
}

static void test_regimes() {
    const uint32_t seeds[] = {101u, 202u, 303u, 404u};

    // Regime 1a: QSA-shaped 131K, k=2048 (verify >= 97% hit rate & focused crossing bin).
    {
        const int64_t n = 131072;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n));
        std::vector<int32_t> out(static_cast<size_t>(k));
        int hits = 0;
        int64_t max_cross = 0;
        for (uint32_t s : seeds) {
            fill_qsa_row(row, s);
            const topk_gvr_stats st = topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
            verify_exact_topk(row.data(), out.data(), n, k, "QSA 131K k=2048");
            if (!st.used_fallback) {
                ++hits;
                max_cross = std::max(max_cross, st.crossing_bin_count);
            }
        }
        std::printf("REGIME QSA_131K: hits=%d/4 max_crossing_bin=%lld\n", hits, static_cast<long long>(max_cross));
        CHECK(hits == 4, "QSA 131K hit rate must be 100%");
        CHECK(max_cross <= 64, "QSA 131K focused crossing bin must stay small");
    }

    // Regime 1b: QSA-shaped 262K, k=2048.
    {
        const int64_t n = 262144;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n));
        std::vector<int32_t> out(static_cast<size_t>(k));
        int hits = 0;
        int64_t max_cross = 0;
        for (uint32_t s : seeds) {
            fill_qsa_row(row, s + 500u);
            const topk_gvr_stats st = topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
            verify_exact_topk(row.data(), out.data(), n, k, "QSA 262K k=2048");
            if (!st.used_fallback) {
                ++hits;
                max_cross = std::max(max_cross, st.crossing_bin_count);
            }
        }
        std::printf("REGIME QSA_262K: hits=%d/4 max_crossing_bin=%lld\n", hits, static_cast<long long>(max_cross));
        CHECK(hits == 4, "QSA 262K hit rate must be 100%");
        CHECK(max_cross <= 96, "QSA 262K focused crossing bin must stay small");
    }

    // Regime 2: Gaussian 65K, k=2048.
    {
        const int64_t n = 65536;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n));
        std::vector<int32_t> out(static_cast<size_t>(k));
        for (uint32_t s : seeds) {
            std::mt19937 rng(s + 900u);
            std::normal_distribution<float> d(0.0f, 1.0f);
            for (int64_t i = 0; i < n; ++i) {
                row[static_cast<size_t>(i)] = d(rng);
            }
            topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
            verify_exact_topk(row.data(), out.data(), n, k, "Gaussian 65K k=2048");
        }
    }

    // Regime 3: Adversarial clustered ties + bimodal spikes 65K, k=2048.
    {
        const int64_t n = 65536;
        const int k = 2048;
        std::vector<float> row(static_cast<size_t>(n));
        std::vector<int32_t> out(static_cast<size_t>(k));
        for (uint32_t s : seeds) {
            std::mt19937 rng(s + 1300u);
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t r = rng() % 100u;
                if (r < 2u) {
                    row[static_cast<size_t>(i)] = 50.0f;
                } else if (r < 12u) {
                    row[static_cast<size_t>(i)] = 10.0f;
                } else {
                    row[static_cast<size_t>(i)] = static_cast<float>(static_cast<int>(rng() % 5u));
                }
            }
            topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
            verify_exact_topk(row.data(), out.data(), n, k, "Adversarial ties/bimodal 65K k=2048");
        }
    }

    // Regime 4: Vocab-shaped 248,320 logits, k=64.
    {
        const int64_t n = 248320;
        const int k = 64;
        std::vector<float> row(static_cast<size_t>(n));
        std::vector<int32_t> out(static_cast<size_t>(k));
        int hits = 0;
        for (uint32_t s : seeds) {
            std::mt19937 rng(s + 1700u);
            std::normal_distribution<float> d(0.0f, 3.0f);
            for (int64_t i = 0; i < n; ++i) {
                row[static_cast<size_t>(i)] = d(rng);
            }
            // Inject a few sharp logit peaks like real greedy/top-p distributions.
            for (int p = 0; p < 12; ++p) {
                row[static_cast<size_t>((rng() % static_cast<uint32_t>(n)))] = 18.0f + static_cast<float>(p) * 0.5f;
            }
            const topk_gvr_stats st = topk_gvr_select_row_cpu(row.data(), out.data(), n, k);
            verify_exact_topk(row.data(), out.data(), n, k, "Vocab 248K k=64");
            if (!st.used_fallback) {
                ++hits;
            }
        }
        std::printf("REGIME VOCAB_248K: hits=%d/4\n", hits);
        CHECK(hits >= 3, "Vocab 248K should hit GVR fast path on majority of rows");
    }
}

int main() {
    test_flag_parser_default_off();
    test_key_ordering();
    test_bitonic_sort_and_bins();
    test_edge_cases();
    test_regimes();

    std::printf("test-topk-gvr: checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
