#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-sycl/topk-moe-width.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

static void test_env_parsing_valid_and_malformed() {
    // All unset -> OFF, default min_k=2
    {
        const auto c = parse_moe_width_env_values(nullptr, nullptr, nullptr, nullptr);
        CHECK(c.top_p == 0.0f);
        CHECK(c.min_k == 2);
        CHECK(c.max_k == 0);
        CHECK(c.delta_k == 0);
        CHECK(compute_moe_width_eff_max_k(10, c) == 10);
    }

    // Valid values
    {
        const auto c = parse_moe_width_env_values("0.85", "3", "8", "-1");
        CHECK(std::fabs(c.top_p - 0.85f) < 1e-6f);
        CHECK(c.min_k == 3);
        CHECK(c.max_k == 8);
        CHECK(c.delta_k == -1);
        CHECK(compute_moe_width_eff_max_k(10, c) == 8);
    }

    // Trailing garbage & non-numeric -> OFF / default 2 for min_k (M2)
    {
        const auto c = parse_moe_width_env_values("0.8abc", "abc", "7foo", "-2bar");
        CHECK(c.top_p == 0.0f);
        CHECK(c.min_k == 2);
        CHECK(c.max_k == 0);
        CHECK(c.delta_k == 0);
        CHECK(compute_moe_width_eff_max_k(10, c) == 10);
    }

    // Leading whitespace rejected
    {
        const auto c = parse_moe_width_env_values(" 0.8", " 3", " 8", " -2");
        CHECK(c.top_p == 0.0f);
        CHECK(c.min_k == 2);
        CHECK(c.max_k == 0);
        CHECK(c.delta_k == 0);
    }

    // Out-of-bounds top_p: 0, 1, negative, NaN, Inf, ERANGE
    for (const char * bad_p : { "0", "0.0", "1", "1.0", "-0.5", "nan", "inf", "-inf", "1e999" }) {
        const auto c = parse_moe_width_env_values(bad_p, "2", "0", "0");
        CHECK(c.top_p == 0.0f);
    }

    // Non-positive min_k -> default 2
    for (const char * bad_mk : { "0", "-1", "-999", "", "1.5" }) {
        const auto c = parse_moe_width_env_values("0.8", bad_mk, "0", "0");
        CHECK(c.min_k == 2);
    }

    // Extreme DELTA values: INT_MAX, INT_MIN, LLONG_MAX, ERANGE overflow (M2: no signed UB)
    {
        const auto c_imax = parse_moe_width_env_values(nullptr, nullptr, nullptr, "2147483647");
        CHECK(c_imax.delta_k == 2147483647LL);
        CHECK(compute_moe_width_eff_max_k(10, c_imax) == 10);

        const auto c_imin = parse_moe_width_env_values(nullptr, nullptr, nullptr, "-2147483648");
        CHECK(compute_moe_width_eff_max_k(10, c_imin) == 1);

        const auto c_lmax = parse_moe_width_env_values(nullptr, nullptr, nullptr, "9223372036854775807");
        CHECK(compute_moe_width_eff_max_k(10, c_lmax) == 10);

        const auto c_erange = parse_moe_width_env_values(nullptr, nullptr, nullptr, "99999999999999999999999999");
        CHECK(c_erange.delta_k == 0);
        CHECK(compute_moe_width_eff_max_k(10, c_erange) == 10);
    }
}

static void test_pruning_and_renorm_math() {
    // 1. Flag OFF -> byte-identical
    {
        float   w[4]   = { 0.4f, 0.3f, 0.2f, 0.1f };
        int32_t ids[4] = { 10, 20, 30, 40 };
        moe_width_prune_host_ref(w, ids, 4, 0.0f, 2, 4);
        CHECK(w[0] == 0.4f && w[1] == 0.3f && w[2] == 0.2f && w[3] == 0.1f);
        CHECK(ids[0] == 10 && ids[1] == 20 && ids[2] == 30 && ids[3] == 40);
    }

    // 2. Static max_k cap (k-2) preserves total weight sum (including unnormalized total_w != 1)
    {
        float   w[4]   = { 0.20f, 0.15f, 0.10f, 0.05f }; // total = 0.50
        int32_t ids[4] = { 5, 6, 7, 8 };
        moe_width_prune_host_ref(w, ids, 4, 0.0f, 2, 2);
        CHECK(ids[0] == 5 && ids[1] == 6 && ids[2] == -1 && ids[3] == -1);
        CHECK(w[2] == 0.0f && w[3] == 0.0f);
        const float sum = w[0] + w[1];
        CHECK(std::fabs(sum - 0.50f) < 1e-5f);
        CHECK(std::fabs(w[0] / w[1] - 0.20f / 0.15f) < 1e-5f);
    }

    // 3. Dynamic top_p + min_k floor + tie weights
    {
        // Concentrated weights: lane 0 alone has 0.95 >= top_p 0.80, but min_k=2 forces keeping lane 0 & 1
        float   w[4]   = { 0.95f, 0.02f, 0.02f, 0.01f };
        int32_t ids[4] = { 1, 2, 3, 4 };
        moe_width_prune_host_ref(w, ids, 4, 0.80f, 2, 4);
        CHECK(ids[0] == 1 && ids[1] == 2 && ids[2] == -1 && ids[3] == -1);
        CHECK(std::fabs((w[0] + w[1]) - 1.0f) < 1e-5f);
    }
    {
        // Equal-weight tie: 4 x 0.25, top_p=0.50 -> excl_cum = [0.0, 0.25, 0.50, 0.75] -> keeps lanes 0,1
        float   w[4]   = { 0.25f, 0.25f, 0.25f, 0.25f };
        int32_t ids[4] = { 11, 12, 13, 14 };
        moe_width_prune_host_ref(w, ids, 4, 0.50f, 1, 4);
        CHECK(ids[0] == 11 && ids[1] == 12 && ids[2] == -1 && ids[3] == -1);
        CHECK(std::fabs((w[0] + w[1]) - 1.0f) < 1e-5f);
    }

    // 4. Non-finite & overflow guards (M1): +Inf, NaN, and 0 * Inf overflow must NEVER produce NaN
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();

        // +Inf total_w with zero kept_w lane: must fall back to renorm=1.0, zero lane stays 0.0 (not NaN)
        CHECK(compute_moe_width_renorm(inf, 1.0f) == 1.0f);
        CHECK(compute_moe_width_renorm(1.0f, inf) == 1.0f);
        CHECK(compute_moe_width_renorm(nan, 1.0f) == 1.0f);
        CHECK(compute_moe_width_renorm(1.0f, nan) == 1.0f);

        // Overflow of total_w / kept_sum -> +Inf: must fall back to renorm=1.0
        CHECK(compute_moe_width_renorm(1e38f, 1e-38f) == 1.0f);
        // Zero lane multiplied by even an infinite renorm must still yield 0.0f, never NaN
        CHECK(apply_moe_width_renorm_lane(0.0f, inf) == 0.0f);

        // End-to-end host ref with extreme weights + zero kept lane
        float   w_ovf[4] = { 1e-38f, 0.0f, 1e38f, 0.0f };
        int32_t ids_ovf[4] = { 1, 2, 3, 4 };
        moe_width_prune_host_ref(w_ovf, ids_ovf, 4, 0.0f, 2, 2);
        for (int i = 0; i < 4; ++i) {
            CHECK(!std::isnan(w_ovf[i]));
        }
        CHECK(w_ovf[1] == 0.0f);
        CHECK(ids_ovf[2] == -1 && ids_ovf[3] == -1);

        // +Inf lane under top_p pruning: finite_total guard prevents inf/inf=NaN poisoning excl_cum
        float   w_inf[4]   = { inf, 0.2f, 0.1f, 0.1f };
        int32_t ids_inf[4] = { 1, 2, 3, 4 };
        moe_width_prune_host_ref(w_inf, ids_inf, 4, 0.50f, 1, 4);
        CHECK(ids_inf[0] == 1 && ids_inf[1] == 2 && ids_inf[2] == 3 && ids_inf[3] == 4);
        CHECK(!std::isnan(w_inf[0]) && w_inf[1] == 0.2f && w_inf[2] == 0.1f && w_inf[3] == 0.1f);
    }

    // 5. n_expert_used > WARP_SIZE -> no-op
    {
        std::vector<float>   w(33, 1.0f / 33.0f);
        std::vector<int32_t> ids(33);
        for (int i = 0; i < 33; ++i) ids[i] = i;
        moe_width_prune_host_ref(w.data(), ids.data(), 33, 0.5f, 2, 10, 32);
        for (int i = 0; i < 33; ++i) {
            CHECK(ids[i] == i);
        }
    }
}

static void test_cpu_get_rows_sentinel_i32_and_float() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    // Build graph testing I32, F32, F16, and BF16 get_rows with -1 sentinel + valid rows
    const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 1024 * 64;
    std::vector<uint8_t> mem(ctx_size);
    struct ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    ggml_tensor * src_i32  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  1, 4);
    ggml_tensor * src_f32  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  3, 4);
    ggml_tensor * src_f16  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16,  3, 4);
    ggml_tensor * src_bf16 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 3, 4);
    ggml_tensor * idx      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  4);

    ggml_tensor * dst_i32  = ggml_get_rows(ctx, src_i32,  idx);
    ggml_tensor * dst_f32  = ggml_get_rows(ctx, src_f32,  idx);
    ggml_tensor * dst_f16  = ggml_get_rows(ctx, src_f16,  idx);
    ggml_tensor * dst_bf16 = ggml_get_rows(ctx, src_bf16, idx);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr);

    const int32_t table_i32[4] = { 100, 200, 300, 400 };
    ggml_backend_tensor_set(src_i32, table_i32, 0, sizeof(table_i32));

    float       table_f32[12];
    ggml_fp16_t table_f16[12];
    ggml_bf16_t table_bf16[12];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 3; ++c) {
            const float val = float((r + 1) * 10 + c + 1);
            table_f32[r * 3 + c]  = val;
            table_f16[r * 3 + c]  = ggml_fp32_to_fp16(val);
            table_bf16[r * 3 + c] = ggml_fp32_to_bf16(val);
        }
    }
    ggml_backend_tensor_set(src_f32,  table_f32,  0, sizeof(table_f32));
    ggml_backend_tensor_set(src_f16,  table_f16,  0, sizeof(table_f16));
    ggml_backend_tensor_set(src_bf16, table_bf16, 0, sizeof(table_bf16));

    const int32_t ids[4] = { 2, -1, 0, -1 };
    ggml_backend_tensor_set(idx, ids, 0, sizeof(ids));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst_i32);
    ggml_build_forward_expand(gf, dst_f32);
    ggml_build_forward_expand(gf, dst_f16);
    ggml_build_forward_expand(gf, dst_bf16);

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

    int32_t out_i32[4] = {};
    ggml_backend_tensor_get(dst_i32, out_i32, 0, sizeof(out_i32));
    CHECK(out_i32[0] == 300);
    CHECK(out_i32[1] == -1);
    CHECK(out_i32[2] == 100);
    CHECK(out_i32[3] == -1);

    for (ggml_tensor * dt : { dst_f32, dst_f16, dst_bf16 }) {
        float out[12] = {};
        ggml_backend_tensor_get(dt, out, 0, sizeof(out));
        // row 0 -> src row 2 (31, 32, 33)
        CHECK(std::fabs(out[0] - 31.0f) < 0.5f && std::fabs(out[1] - 32.0f) < 0.5f && std::fabs(out[2] - 33.0f) < 0.5f);
        // row 1 -> -1 sentinel -> zeroed
        CHECK(out[3] == 0.0f && out[4] == 0.0f && out[5] == 0.0f);
        // row 2 -> src row 0 (11, 12, 13)
        CHECK(std::fabs(out[6] - 11.0f) < 0.5f && std::fabs(out[7] - 12.0f) < 0.5f && std::fabs(out[8] - 13.0f) < 0.5f);
        // row 3 -> -1 sentinel -> zeroed
        CHECK(out[9] == 0.0f && out[10] == 0.0f && out[11] == 0.0f);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}


static void test_overlap_range_and_mode_selection() {
    // Range overlap edge cases: empty, disjoint, touching, partial, contained, wrap-around safe.
    CHECK(!moe_ranges_overlap(1000, 0, 1000, 16));
    CHECK(!moe_ranges_overlap(1000, 16, 1000, 0));
    CHECK(!moe_ranges_overlap(1000, 16, 1016, 16));
    CHECK(!moe_ranges_overlap(1016, 16, 1000, 16));
    CHECK(moe_ranges_overlap(1000, 16, 1015, 16));
    CHECK(moe_ranges_overlap(1000, 64, 1016, 16));
    CHECK(moe_ranges_overlap(UINTPTR_MAX - 8, 16, UINTPTR_MAX - 4, 8));

    // Active helper checks
    moe_width_env_config off_cfg = parse_moe_width_env_values(nullptr, nullptr, nullptr, nullptr);
    moe_width_env_config d2_cfg  = parse_moe_width_env_values(nullptr, nullptr, nullptr, "-2");
    moe_width_env_config tp_cfg  = parse_moe_width_env_values("0.85", "2", nullptr, nullptr);
    CHECK(!moe_width_is_active(10, off_cfg, 32));
    CHECK(moe_width_is_active(10, d2_cfg, 32));
    CHECK(moe_width_is_active(8, tp_cfg, 32));
    CHECK(!moe_width_is_active(33, d2_cfg, 32)); // exceeds WARP_SIZE

    // Strict "1"-only bool flag parser (GGML_SYCL_TOPK_MOE_ALLOW_OVERLAP)
    CHECK(moe_width_parse_bool_flag_strict("1"));
    CHECK(!moe_width_parse_bool_flag_strict(nullptr));
    CHECK(!moe_width_parse_bool_flag_strict(""));
    CHECK(!moe_width_parse_bool_flag_strict("0"));
    CHECK(!moe_width_parse_bool_flag_strict("2"));
    CHECK(!moe_width_parse_bool_flag_strict("-1"));
    CHECK(!moe_width_parse_bool_flag_strict("1abc"));
    CHECK(!moe_width_parse_bool_flag_strict(" 1"));
    CHECK(!moe_width_parse_bool_flag_strict("1 "));
    CHECK(!moe_width_parse_bool_flag_strict("true"));

    // Unsafe overlaps always refuse (including n_rows == 1 and allow_overlap == true)
    CHECK(select_topk_moe_overlap_mode(1, true,  false, false, false, true,  16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(1, false, true,  false, false, true,  16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(1, true,  false, true,  false, false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(1, false, true,  true,  false, false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(4, true,  false, false, false, true,  16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(4, false, true,  true,  false, true,  16) == topk_moe_overlap_mode::REFUSE);

    // No overlap -> NONE regardless of allow_overlap
    CHECK(select_topk_moe_overlap_mode(4, false, false, false, false, false, 16) == topk_moe_overlap_mode::NONE);

    // Single row with logits or bias overlap -> NONE (reads entire row before writing)
    CHECK(select_topk_moe_overlap_mode(1, false, false, true,  false, false, 16) == topk_moe_overlap_mode::NONE);
    CHECK(select_topk_moe_overlap_mode(1, false, false, false, true,  false, 16) == topk_moe_overlap_mode::NONE);

    // Multi-row with logits overlap: refused when flag OFF (preserves live SHA parity),
    // WG_BARRIER for 2..=16, POOL_STAGE for >16 or when bias overlaps or max_barrier_rows < 2.
    CHECK(select_topk_moe_overlap_mode(2,  false, false, true,  false, false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(2,  false, false, true,  false, true,  16) == topk_moe_overlap_mode::WG_BARRIER);
    CHECK(select_topk_moe_overlap_mode(4,  false, false, true,  false, false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(4,  false, false, true,  false, true,  16) == topk_moe_overlap_mode::WG_BARRIER);
    CHECK(select_topk_moe_overlap_mode(8,  false, false, true,  false, true,  16) == topk_moe_overlap_mode::WG_BARRIER);
    CHECK(select_topk_moe_overlap_mode(16, false, false, true,  false, true,  16) == topk_moe_overlap_mode::WG_BARRIER);
    CHECK(select_topk_moe_overlap_mode(17, false, false, true,  false, true,  16) == topk_moe_overlap_mode::POOL_STAGE);
    CHECK(select_topk_moe_overlap_mode(4,  false, false, true,  true,  true,  16) == topk_moe_overlap_mode::POOL_STAGE);
    CHECK(select_topk_moe_overlap_mode(4,  false, false, true,  false, true,   1) == topk_moe_overlap_mode::POOL_STAGE);

    // Bias-only overlap (logits_overlap=false, bias_overlap=true)
    CHECK(select_topk_moe_overlap_mode(4,  false, false, false, true,  false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(4,  false, false, false, true,  true,  16) == topk_moe_overlap_mode::POOL_STAGE);
    std::printf("  test_overlap_range_and_mode_selection: PASS\n");
}

static void test_flag_off_safety_refusal_and_leaf_scan() {
    // Pin deliberate safety fix: flag-OFF (allow_overlap=false) refuses unsafe aliasing
    // (ids/weights overlap or unexpected external src overlap) even at n_rows == 1.
    CHECK(select_topk_moe_overlap_mode(1, true,  false, false, false, false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(1, false, true,  false, false, false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(1, true,  false, true,  true,  false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(1, false, true,  true,  true,  false, 16) == topk_moe_overlap_mode::REFUSE);

    // Safe single-row logits/bias overlap still selects NONE when flag-OFF (read-before-write).
    CHECK(select_topk_moe_overlap_mode(1, false, false, true,  false, false, 16) == topk_moe_overlap_mode::NONE);
    CHECK(select_topk_moe_overlap_mode(1, false, false, false, true,  false, 16) == topk_moe_overlap_mode::NONE);
    CHECK(select_topk_moe_overlap_mode(1, false, false, true,  true,  false, 16) == topk_moe_overlap_mode::NONE);

    // Multi-row leaf logits/bias overlap refuses safely when flag-OFF, and stages/barriers when flag-ON.
    CHECK(select_topk_moe_overlap_mode(2, false, false, true,  false, false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(2, false, false, false, true,  false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(2, false, false, true,  true,  false, 16) == topk_moe_overlap_mode::REFUSE);
    CHECK(select_topk_moe_overlap_mode(2, false, false, true,  false, true,  16) == topk_moe_overlap_mode::WG_BARRIER);
    CHECK(select_topk_moe_overlap_mode(2, false, false, false, true,  true,  16) == topk_moe_overlap_mode::POOL_STAGE);
    CHECK(select_topk_moe_overlap_mode(2, false, false, true,  true,  true,  16) == topk_moe_overlap_mode::POOL_STAGE);

    // Pin leaf (GGML_OP_NONE) overlap scanning policy: logits and prob_bias leaves are scanned,
    // while unrelated leaves remain skipped.
    int dummy_logits = 0;
    int dummy_bias   = 0;
    int dummy_other  = 0;
    CHECK(!topk_moe_should_scan_overlap_src(nullptr,      true,  &dummy_logits, &dummy_bias));
    CHECK(!topk_moe_should_scan_overlap_src(nullptr,      false, &dummy_logits, &dummy_bias));
    CHECK( topk_moe_should_scan_overlap_src(&dummy_logits, true,  &dummy_logits, &dummy_bias));
    CHECK( topk_moe_should_scan_overlap_src(&dummy_bias,   true,  &dummy_logits, &dummy_bias));
    CHECK(!topk_moe_should_scan_overlap_src(&dummy_other,  true,  &dummy_logits, &dummy_bias));
    CHECK(!topk_moe_should_scan_overlap_src(&dummy_other,  true,  &dummy_logits, nullptr));
    CHECK( topk_moe_should_scan_overlap_src(&dummy_other,  false, &dummy_logits, &dummy_bias));
    CHECK( topk_moe_should_scan_overlap_src(&dummy_other,  false, &dummy_logits, nullptr));
    std::printf("  test_flag_off_safety_refusal_and_leaf_scan: PASS\n");
}

static void test_is_logits_alias() {
    alignas(16) uint8_t buf[256] = {};
    int dummy_logits = 0;
    int dummy_alias  = 0;
    int dummy_other  = 0;

    // Identity matches
    CHECK( topk_moe_is_logits_alias(&dummy_logits, false, nullptr,       buf,     128, &dummy_logits, buf, 128));
    // Exact GGML_OP_RESHAPE alias over logits with same data & span matches
    CHECK( topk_moe_is_logits_alias(&dummy_alias,  true,  &dummy_logits, buf,     128, &dummy_logits, buf, 128));
    // Non-reshape op (e.g. VIEW) must NOT match
    CHECK(!topk_moe_is_logits_alias(&dummy_alias,  false, &dummy_logits, buf,     128, &dummy_logits, buf, 128));
    // Different parent src[0] must NOT match
    CHECK(!topk_moe_is_logits_alias(&dummy_alias,  true,  &dummy_other,  buf,     128, &dummy_logits, buf, 128));
    // Shifted data pointer must NOT match
    CHECK(!topk_moe_is_logits_alias(&dummy_alias,  true,  &dummy_logits, buf + 4, 128, &dummy_logits, buf, 128));
    // Different span must NOT match
    CHECK(!topk_moe_is_logits_alias(&dummy_alias,  true,  &dummy_logits, buf,     64,  &dummy_logits, buf, 128));
    // Null or zero-span inputs must NOT match
    CHECK(!topk_moe_is_logits_alias(nullptr,       true,  &dummy_logits, buf,     128, &dummy_logits, buf, 128));
    CHECK(!topk_moe_is_logits_alias(&dummy_alias,  true,  &dummy_logits, buf,     128, nullptr,       buf, 128));
    CHECK(!topk_moe_is_logits_alias(&dummy_alias,  true,  &dummy_logits, nullptr, 128, &dummy_logits, nullptr, 128));
    CHECK(!topk_moe_is_logits_alias(&dummy_alias,  true,  &dummy_logits, buf,     0,   &dummy_logits, buf, 0));

    // Also validate against real ggml_tensor nodes (GGML_OP_RESHAPE vs GGML_OP_VIEW)
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    ggml_tensor * t_logits   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_tensor * t_reshaped = ggml_reshape_3d(ctx, t_logits, 8, 1, 4);
    ggml_tensor * t_view     = ggml_view_2d(ctx, t_logits, 8, 4, t_logits->nb[1], 0);
    ggml_tensor * t_other    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_tensor * t_other_r  = ggml_reshape_3d(ctx, t_other, 8, 1, 4);
    t_logits->data   = buf;
    t_reshaped->data = buf;
    t_view->data     = buf;
    t_other->data    = buf;
    t_other_r->data  = buf;
    const size_t span = ggml_nbytes(t_logits);
    CHECK( topk_moe_is_logits_alias(t_reshaped, t_reshaped->op == GGML_OP_RESHAPE, t_reshaped->src[0], t_reshaped->data, ggml_nbytes(t_reshaped), t_logits, t_logits->data, span));
    CHECK(!topk_moe_is_logits_alias(t_view,     t_view->op     == GGML_OP_RESHAPE, t_view->src[0],     t_view->data,     ggml_nbytes(t_view),     t_logits, t_logits->data, span));
    CHECK(!topk_moe_is_logits_alias(t_other_r,  t_other_r->op  == GGML_OP_RESHAPE, t_other_r->src[0],  t_other_r->data,  ggml_nbytes(t_other_r),  t_logits, t_logits->data, span));
    ggml_free(ctx);
    std::printf("  test_is_logits_alias: PASS\n");
}

static void test_plan_graph_overlap_callsite() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    ggml_backend_buffer_t backing = ggml_backend_alloc_buffer(cpu, 4096);
    CHECK(backing != nullptr);
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(backing));
    CHECK(base != nullptr);

    auto bind = [&](ggml_tensor * t, size_t offset) {
        t->buffer = backing;
        t->data   = base + offset;
    };

    ggml_init_params params = { 2 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    // Build a delayed_softmax-shaped subgraph (n_rows = 4):
    //   probs_reshaped = reshape(logits)
    //   nodes[0] = argsort(logits)
    //   nodes[1] = view(nodes[0])            -> ids (disjoint at +1024)
    //   nodes[2] = get_rows(probs_reshaped, nodes[1]) -> weights (overlaps logits at +0)
    {
        ggml_tensor * logits         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * probs_reshaped = ggml_reshape_3d(ctx, logits, 8, 1, 4);
        ggml_tensor * argsort        = ggml_argsort(ctx, logits, GGML_SORT_ORDER_DESC);
        ggml_tensor * ids            = ggml_view_2d(ctx, argsort, 2, 4, argsort->nb[1], 0);
        ggml_tensor * weights        = ggml_get_rows(ctx, probs_reshaped, ids);

        bind(logits,         0);
        bind(probs_reshaped, 0);
        bind(argsort,        512);
        bind(ids,            1024);
        bind(weights,        0); // aliases logits & probs_reshaped

        const ggml_tensor * nodes[3] = { argsort, ids, weights };
        const int out_nodes[2]       = { 1, 2 };

        // Exact RESHAPE alias -> logits_overlap=true, WG_BARRIER when allow_overlap=true
        int max_wg_calls = 0;
        const auto p_on = topk_moe_plan_graph_overlap(
            nodes, 0, 3, out_nodes, 2, logits, nullptr, ids, weights, true,
            [&]() { ++max_wg_calls; return 16; });
        CHECK(p_on.mode == topk_moe_overlap_mode::WG_BARRIER);
        CHECK(p_on.logits_overlap);
        CHECK(!p_on.bias_overlap);
        CHECK(max_wg_calls == 1);

        // Smaller max_barrier_rows (2 < n_rows=4) -> POOL_STAGE
        const auto p_pool = topk_moe_plan_graph_overlap(
            nodes, 0, 3, out_nodes, 2, logits, nullptr, ids, weights, true,
            []() { return 2; });
        CHECK(p_pool.mode == topk_moe_overlap_mode::POOL_STAGE);
        CHECK(p_pool.logits_overlap);

        // Flag-OFF at n_rows=4 -> REFUSE, and max_barrier_rows_fn is NOT queried
        max_wg_calls = 0;
        const auto p_off = topk_moe_plan_graph_overlap(
            nodes, 0, 3, out_nodes, 2, logits, nullptr, ids, weights, false,
            [&]() { ++max_wg_calls; return 16; });
        CHECK(p_off.mode == topk_moe_overlap_mode::REFUSE);
        CHECK(p_off.logits_overlap);
        CHECK(max_wg_calls == 0);

        // Non-RESHAPE op (GGML_OP_VIEW) over logits with same data & span must REFUSE
        // (kills any mutant swapping GGML_OP_RESHAPE with GGML_OP_VIEW)
        ggml_tensor * logits_view = ggml_view_3d(ctx, logits, 8, 1, 4, logits->nb[1], logits->nb[1], 0);
        ggml_tensor * weights_v   = ggml_get_rows(ctx, logits_view, ids);
        bind(logits_view, 0);
        bind(weights_v,   0);
        const ggml_tensor * nodes_v[3] = { argsort, ids, weights_v };
        const auto p_view = topk_moe_plan_graph_overlap(
            nodes_v, 0, 3, out_nodes, 2, logits, nullptr, ids, weights_v, true,
            []() { return 16; });
        CHECK(p_view.mode == topk_moe_overlap_mode::REFUSE);

        // Shifted-data GGML_OP_RESHAPE must REFUSE (kills dropping data equality)
        bind(probs_reshaped, 4);
        const auto p_shift = topk_moe_plan_graph_overlap(
            nodes, 0, 3, out_nodes, 2, logits, nullptr, ids, weights, true,
            []() { return 16; });
        CHECK(p_shift.mode == topk_moe_overlap_mode::REFUSE);
        bind(probs_reshaped, 0);

        // Different-span GGML_OP_RESHAPE must REFUSE (kills dropping span equality)
        ggml_tensor * half_logits   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_tensor * half_reshaped = ggml_reshape_3d(ctx, half_logits, 4, 1, 4);
        half_reshaped->src[0] = logits;
        ggml_tensor * weights_h     = ggml_get_rows(ctx, half_reshaped, ids);
        bind(half_reshaped, 0);
        bind(weights_h,     0);
        const ggml_tensor * nodes_h[3] = { argsort, ids, weights_h };
        const auto p_span = topk_moe_plan_graph_overlap(
            nodes_h, 0, 3, out_nodes, 2, logits, nullptr, ids, weights_h, true,
            []() { return 16; });
        CHECK(p_span.mode == topk_moe_overlap_mode::REFUSE);

        // Output-output aliasing (ids overlaps weights) must REFUSE even when allow_overlap=true
        bind(ids, 0);
        const auto p_out_alias = topk_moe_plan_graph_overlap(
            nodes, 0, 3, out_nodes, 2, logits, nullptr, ids, weights, true,
            []() { return 16; });
        CHECK(p_out_alias.mode == topk_moe_overlap_mode::REFUSE);
    }

    // Single-row (n_rows = 1) delayed_softmax parity + n_rows = 1 output aliasing refusal
    {
        ggml_tensor * logits         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
        ggml_tensor * probs_reshaped = ggml_reshape_3d(ctx, logits, 8, 1, 1);
        ggml_tensor * argsort        = ggml_argsort(ctx, logits, GGML_SORT_ORDER_DESC);
        ggml_tensor * ids            = ggml_view_2d(ctx, argsort, 2, 1, argsort->nb[1], 0);
        ggml_tensor * weights        = ggml_get_rows(ctx, probs_reshaped, ids);

        bind(logits,         0);
        bind(probs_reshaped, 0);
        bind(argsort,        512);
        bind(ids,            1024);
        bind(weights,        0);

        const ggml_tensor * nodes[3] = { argsort, ids, weights };
        const int out_nodes[2]       = { 1, 2 };

        const auto p_1row = topk_moe_plan_graph_overlap(
            nodes, 0, 3, out_nodes, 2, logits, nullptr, ids, weights, false,
            []() { CHECK(false); return 16; });
        CHECK(p_1row.mode == topk_moe_overlap_mode::NONE);
        CHECK(p_1row.logits_overlap);

        // n_rows=1 with ids/weights aliasing still REFUSES (deliberate safety fix)
        bind(ids, 0);
        const auto p_1row_out = topk_moe_plan_graph_overlap(
            nodes, 0, 3, out_nodes, 2, logits, nullptr, ids, weights, false,
            []() { CHECK(false); return 16; });
        CHECK(p_1row_out.mode == topk_moe_overlap_mode::REFUSE);
    }

    // Leaf (GGML_OP_NONE) prob_bias overlap vs unrelated leaf vs elided internal node
    {
        ggml_tensor * logits    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * prob_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
        ggml_tensor * unrelated = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
        ggml_tensor * probs     = ggml_soft_max(ctx, logits);
        ggml_tensor * probs_r   = ggml_reshape_3d(ctx, probs, 8, 1, 4);
        ggml_tensor * biased    = ggml_add(ctx, probs, prob_bias);
        ggml_tensor * argsort   = ggml_argsort(ctx, biased, GGML_SORT_ORDER_DESC);
        ggml_tensor * ids       = ggml_view_2d(ctx, argsort, 2, 4, argsort->nb[1], 0);
        ggml_tensor * weights   = ggml_get_rows(ctx, probs_r, ids);

        bind(logits,    0);
        bind(prob_bias, 2048);
        bind(unrelated, 2048);
        bind(probs,     2048); // elided intermediate node overlapping weights at 2048
        bind(probs_r,   2048); // elided intermediate reshape overlapping weights at 2048
        bind(biased,    1536);
        bind(argsort,   512);
        bind(ids,       1024);
        bind(weights,   2048); // overlaps prob_bias (leaf) and probs/probs_r (elided)

        const ggml_tensor * nodes[6] = { probs, probs_r, biased, argsort, ids, weights };
        const int out_nodes[2]       = { 4, 5 };

        // Leaf prob_bias overlap -> REFUSE when flag-OFF, POOL_STAGE when flag-ON
        const auto p_bias_off = topk_moe_plan_graph_overlap(
            nodes, 0, 6, out_nodes, 2, logits, prob_bias, ids, weights, false,
            []() { return 16; });
        CHECK(p_bias_off.mode == topk_moe_overlap_mode::REFUSE);
        CHECK(p_bias_off.bias_overlap);
        CHECK(!p_bias_off.logits_overlap);

        const auto p_bias_on = topk_moe_plan_graph_overlap(
            nodes, 0, 6, out_nodes, 2, logits, prob_bias, ids, weights, true,
            []() { return 16; });
        CHECK(p_bias_on.mode == topk_moe_overlap_mode::POOL_STAGE);
        CHECK(p_bias_on.bias_overlap);

        // Replace prob_bias arg with nullptr (making biased->src[1] an unrelated leaf) and verify
        // both the unrelated leaf is skipped AND elided internal `probs`/`probs_r` are ignored -> NONE.
        biased->src[1] = unrelated;
        const auto p_unrel = topk_moe_plan_graph_overlap(
            nodes, 0, 6, out_nodes, 2, logits, nullptr, ids, weights, false,
            []() { return 16; });
        CHECK(p_unrel.mode == topk_moe_overlap_mode::NONE);
        CHECK(!p_unrel.logits_overlap);
        CHECK(!p_unrel.bias_overlap);
    }

    ggml_free(ctx);
    ggml_backend_buffer_free(backing);
    ggml_backend_free(cpu);
    std::printf("  test_plan_graph_overlap_callsite: PASS\n");
}

int main() {
    test_env_parsing_valid_and_malformed();
    test_pruning_and_renorm_math();
    test_cpu_get_rows_sentinel_i32_and_float();
    test_overlap_range_and_mode_selection();
    test_flag_off_safety_refusal_and_leaf_scan();
    test_is_logits_alias();
    test_plan_graph_overlap_callsite();
    std::printf("test-moe-width-slider: ALL TESTS PASSED\n");
    return 0;
}
