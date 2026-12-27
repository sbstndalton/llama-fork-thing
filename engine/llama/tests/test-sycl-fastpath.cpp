#include "fastpath.hpp"
#include "compat_shims/compat_shims.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_checks_run = 0;
#define CHECK(cond) do { \
    ++g_checks_run; \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

static void test_parse_empty_and_null() {
    std::vector<std::string> unk;
    CHECK(ggml_sycl_fastpath_parse_disable_mask(nullptr, &unk) == GGML_SYCL_FP_NONE);
    CHECK(unk.empty());
    CHECK(ggml_sycl_fastpath_parse_disable_mask("", &unk) == GGML_SYCL_FP_NONE);
    CHECK(unk.empty());
    CHECK(ggml_sycl_fastpath_parse_disable_mask("   , ;  ", &unk) == GGML_SYCL_FP_NONE);
    CHECK(unk.empty());
}

static void test_parse_single_multi_and_unknown() {
    std::vector<std::string> unk;
    const uint64_t m = ggml_sycl_fastpath_parse_disable_mask(
        " Dense_ESIMD, mmid_glu_fused ; FA_DPAS bogus_op q8_0_wide_ncols q8_0_kv ", &unk);
    const uint64_t expected =
        GGML_SYCL_FP_DENSE_ESIMD |
        GGML_SYCL_FP_MMID_GLU_FUSED |
        GGML_SYCL_FP_FA_DPAS |
        GGML_SYCL_FP_Q8_0_WIDE_NCOLS |
        GGML_SYCL_FP_Q8_0_KV;
    CHECK(m == expected);
    CHECK(unk.size() == 1 && unk[0] == "bogus_op");
}

static void test_parse_all() {
    std::vector<std::string> unk;
    CHECK(ggml_sycl_fastpath_parse_disable_mask("ALL", &unk) == GGML_SYCL_FP_ALL);
    CHECK(unk.empty());
    CHECK(ggml_sycl_fastpath_parse_disable_mask("*", &unk) == GGML_SYCL_FP_ALL);
}

static void test_apply_per_op_downgrade() {
    ggml_sycl_fastpath_state st;
    st.enable_esimd     = 1;
    st.enable_xmx_esimd = 1;
    st.mmid_esimd       = 1;
    st.mmid_glu_fused   = 1;
    st.mmid_grouped     = 3;
    st.moe_fast_v2      = 7;
    st.q8_1_cache       = 1;
    st.f32_mmv_fast     = 1;
    st.fa_dpas          = 1;
    st.sparse_fa        = 1;
    st.indexer_dpas     = 1;
    st.hc_fused         = 1;
    st.enable_graph     = 1;
    st.async_h2d        = 1;
    st.async_event_wait = 1;
    st.comm_device_wait = 1;
    st.q8_0_wide_ncols  = 1;
    st.matmul_cache     = 1;

    ggml_sycl_fastpath_apply_disable_mask(
        GGML_SYCL_FP_DENSE_ESIMD | GGML_SYCL_FP_Q8_0_WIDE_NCOLS, st);

    CHECK(st.enable_esimd == 0);
    CHECK(st.q8_0_wide_ncols == 0);
    CHECK(st.enable_xmx_esimd == 1);
    CHECK(st.mmid_grouped == 3);
    CHECK(st.moe_fast_v2 == 7);
    CHECK(st.fa_dpas == 1);

    ggml_sycl_fastpath_apply_disable_mask(GGML_SYCL_FP_ALL, st);
    CHECK(st.enable_xmx_esimd == 0 && st.mmid_grouped == 0 && st.moe_fast_v2 == 0 && st.fa_dpas == 0 && st.matmul_cache == 0);
}

static void test_report_json() {
    ggml_sycl_fastpath_state st;
    st.mmid_glu_fused  = 1;
    st.mmid_grouped    = 3;
    st.moe_fast_v2     = 2;
    st.q8_0_wide_ncols = 1;
    const std::string j = ggml_sycl_fastpath_format_report_json(
        true,
        GGML_SYCL_FP_DENSE_ESIMD | GGML_SYCL_FP_Q8_0_KV,
        st,
        {"shim_mtp_draft"});
    CHECK(j.find("\"auto\":true") != std::string::npos);
    CHECK(j.find("\"disabled\":[\"dense_esimd\",\"q8_0_kv\"]") != std::string::npos);
    CHECK(j.find("\"mmid_grouped\":3") != std::string::npos);
    CHECK(j.find("\"moe_fast_v2\":2") != std::string::npos);
    CHECK(j.find("\"q8_0_wide_ncols\":1") != std::string::npos);
    CHECK(j.find("\"shims\":[\"shim_mtp_draft\"]") != std::string::npos);
}

static void test_promote_auto_zero_is_noop() {
    ggml_sycl_graph_traits tr;
    tr.n_devices       = 1;
    tr.has_xmx         = true;
    tr.has_dense_mm    = true;
    tr.has_moe         = true;
    tr.has_iq3_xxs_moe = true;
    tr.has_q8_0_dense  = true;

    ggml_sycl_fastpath_state st;
    ggml_sycl_fastpath_promote_for_traits(false, tr, GGML_SYCL_FP_NONE, GGML_SYCL_FP_NONE, st);
    CHECK(st.mmid_glu_fused == 0);
    CHECK(st.mmid_grouped == 0);
    CHECK(st.moe_fast_v2 == 0);
    CHECK(st.q8_1_cache == 0);
    CHECK(st.f32_mmv_fast == 0);
    CHECK(st.enable_graph == 0);
    CHECK(st.q8_0_wide_ncols == 0);
    CHECK(st.matmul_cache == 0);
}

static void test_promote_1gpu_dense_q8_0() {
    ggml_sycl_graph_traits tr;
    tr.n_devices      = 1;
    tr.has_xmx        = true;
    tr.has_dense_mm   = true;
    tr.has_q8_0_dense = true;

    ggml_sycl_fastpath_state st;
    ggml_sycl_fastpath_promote_for_traits(true, tr, GGML_SYCL_FP_NONE, GGML_SYCL_FP_NONE, st);
    CHECK(st.enable_esimd == 1);
    CHECK(st.enable_xmx_esimd == 1);
    CHECK(st.q8_1_cache == 1);
    CHECK(st.f32_mmv_fast == 1);
    CHECK(st.q8_0_wide_ncols == 1);
    CHECK(st.async_h2d == 1);
    CHECK(st.async_event_wait == 1);
    CHECK(st.comm_device_wait == 0);
    CHECK(st.enable_graph == 1);
    CHECK(st.mmid_glu_fused == 0);
    CHECK(st.mmid_grouped == 0);
    CHECK(st.moe_fast_v2 == 0);
}

static void test_promote_2gpu_moe_traits() {
    ggml_sycl_graph_traits tr;
    tr.n_devices       = 2;
    tr.has_xmx         = true;
    tr.has_dense_mm    = true;
    tr.has_moe         = true;
    tr.has_iq4_nl_moe  = true;

    ggml_sycl_fastpath_state st;
    ggml_sycl_fastpath_promote_for_traits(true, tr, GGML_SYCL_FP_NONE, GGML_SYCL_FP_NONE, st);
    CHECK(st.mmid_glu_fused == 1);
    CHECK(st.mmid_grouped == 3);
    CHECK(st.moe_fast_v2 == 2);
    CHECK(st.comm_device_wait == 1);
    CHECK(st.enable_graph == 0);
    CHECK(st.q8_1_cache == 1);
    CHECK(st.f32_mmv_fast == 1);

    tr.has_iq4_nl_moe  = false;
    tr.has_iq3_xxs_moe = true;
    tr.has_q2_0_moe    = true;
    ggml_sycl_fastpath_state st2;
    ggml_sycl_fastpath_promote_for_traits(true, tr, GGML_SYCL_FP_NONE, GGML_SYCL_FP_NONE, st2);
    CHECK(st2.moe_fast_v2 == 5);
}

static void test_explicit_env_and_disable_precedence() {
    ggml_sycl_graph_traits tr;
    tr.n_devices       = 1;
    tr.has_xmx         = true;
    tr.has_dense_mm    = true;
    tr.has_moe         = true;
    tr.has_iq4_nl_moe  = true;

    ggml_sycl_fastpath_state st;
    st.enable_graph = 0;
    ggml_sycl_fastpath_promote_for_traits(
        true, tr,
        GGML_SYCL_FP_SYCL_GRAPH,
        GGML_SYCL_FP_MOE_FAST_V2 | GGML_SYCL_FP_Q8_1_CACHE,
        st);
    CHECK(st.enable_graph == 0);
    CHECK(st.moe_fast_v2 == 0);
    CHECK(st.q8_1_cache == 0);
    CHECK(st.mmid_glu_fused == 1);
    CHECK(st.mmid_grouped == 3);
    CHECK(st.f32_mmv_fast == 1);
}

static void test_init_and_apply_graph_traits_end_to_end() {
    unsetenv("GGML_SYCL_FASTPATH_AUTO");
    unsetenv("GGML_SYCL_OP_DISABLE");
    unsetenv("GGML_SYCL_FASTPATH_REPORT");
    unsetenv("GGML_SYCL_MOE_FAST_V2");
    ggml_sycl_fastpath_state st;
    ggml_sycl_fastpath_init_and_apply(st);
    CHECK(!ggml_sycl_fastpath_auto_enabled());
    CHECK(ggml_sycl_fastpath_moe_fast_v2() == 0);

    ggml_sycl_graph_traits tr;
    tr.n_devices = 2; tr.has_xmx = true; tr.has_moe = true; tr.has_iq4_nl_moe = true;
    CHECK(!ggml_sycl_fastpath_apply_graph_traits(tr, st));
    CHECK(ggml_sycl_fastpath_moe_fast_v2() == 0);

    setenv("GGML_SYCL_FASTPATH_AUTO", "1", 1);
    setenv("GGML_SYCL_FASTPATH_REPORT", "1", 1);
    ggml_sycl_fastpath_init_and_apply(st);
    CHECK(ggml_sycl_fastpath_apply_graph_traits(tr, st));
    CHECK(ggml_sycl_fastpath_moe_fast_v2() == 2);
    CHECK(st.mmid_grouped == 3);
}

static void test_global_default_cache_ram_sizing() {
    CHECK(ggml_sycl_fastpath_recommend_cache_ram_mib(0) == 1024);
    CHECK(ggml_sycl_fastpath_recommend_cache_ram_mib(2048) == 1024);
    CHECK(ggml_sycl_fastpath_recommend_cache_ram_mib(32768) == 8192);
    CHECK(ggml_sycl_fastpath_recommend_cache_ram_mib(65536) == 12288); // capped at 12 GiB
}

static void test_global_default_draft_sampling() {
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_draft_sampling(nullptr), "greedy") == 0);
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_draft_sampling("none"), "greedy") == 0);
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_draft_sampling("draft-mtp"), "probabilistic") == 0);
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_draft_sampling("draft-dflash2"), "probabilistic") == 0);
}

static void test_verify_once_q8_0_kv_policy() {
    // AUTO=0 -> always f16
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_kv_type(false, true, GGML_SYCL_FP_NONE), "f16") == 0);
    // AUTO=1 but uncalibrated / failed calibration -> safe fallback f16
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_kv_type(true, false, GGML_SYCL_FP_NONE), "f16") == 0);
    // AUTO=1 + calibrated PASS + not disabled -> q8_0
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_kv_type(true, true, GGML_SYCL_FP_NONE), "q8_0") == 0);
    // AUTO=1 + calibrated PASS + per-op safe downgrade q8_0_kv -> f16
    CHECK(std::strcmp(ggml_sycl_fastpath_recommend_kv_type(true, true, GGML_SYCL_FP_Q8_0_KV), "f16") == 0);
}

static void test_compat_shims_selection() {
    // DFlash2 block drafter shim
    auto s1 = ggml_sycl_compat::select_compat_shims({ "draft-dflash2", "qwen4exp" });
    CHECK(s1.size() == 1 && std::string(s1[0].name) == "shim_dflash2_draft");
    CHECK(s1[0].draft_p_min == 0.6 && s1[0].draft_n_max == 7);

    // MTP drafter shim
    auto s2 = ggml_sycl_compat::select_compat_shims({ "draft-mtp", "qwen35" });
    CHECK(s2.size() == 1 && std::string(s2[0].name) == "shim_mtp_draft");
    CHECK(s2[0].draft_p_min == 0.0 && s2[0].draft_n_max == 3);

    // Inkling2 arch shim (disposable, isolated)
    auto s3 = ggml_sycl_compat::select_compat_shims({ "none", "inkling2" });
    CHECK(s3.size() == 1 && std::string(s3[0].name) == "shim_inkling2_arch");
    CHECK(s3[0].env_defaults.size() == 2);

    // Standard model needs zero shims
    auto s4 = ggml_sycl_compat::select_compat_shim_names({ "none", "gemma4" });
    CHECK(s4.empty());
}

static void test_runtime_shim_wiring() {
    unsetenv("UNSLOTH_DRAFT_UBATCH_AUTO");
    unsetenv("AE_DFLASH_DRAFT_VOCAB");
    unsetenv("GGML_SYCL_FA_DPAS_F16_WAVE32");

    // AUTO=0 -> strictly no-op (zero env vars written, zero shims active)
    auto sh0 = ggml_sycl_fastpath_apply_runtime_shims(false, "draft-dflash2", "inkling2");
    CHECK(sh0.empty());
    CHECK(std::getenv("UNSLOTH_DRAFT_UBATCH_AUTO") == nullptr);
    CHECK(std::getenv("GGML_SYCL_FA_DPAS_F16_WAVE32") == nullptr);

    // Explicit user env must never be overwritten even under AUTO=1
    setenv("AE_DFLASH_DRAFT_VOCAB", "65536", 1);
    auto sh1 = ggml_sycl_fastpath_apply_runtime_shims(true, "draft-dflash2", "inkling2");
    CHECK(sh1.size() == 2);
    CHECK(sh1[0] == "shim_dflash2_draft");
    CHECK(sh1[1] == "shim_inkling2_arch");
    CHECK(std::getenv("UNSLOTH_DRAFT_UBATCH_AUTO") != nullptr && std::strcmp(std::getenv("UNSLOTH_DRAFT_UBATCH_AUTO"), "1") == 0);
    CHECK(std::getenv("AE_DFLASH_DRAFT_VOCAB") != nullptr && std::strcmp(std::getenv("AE_DFLASH_DRAFT_VOCAB"), "65536") == 0);
    CHECK(std::getenv("GGML_SYCL_FA_DPAS_F16_WAVE32") != nullptr && std::strcmp(std::getenv("GGML_SYCL_FA_DPAS_F16_WAVE32"), "8") == 0);
}

static void test_delayed_shim_refresh_on_graph_promote() {
    // Simulate llama-server init order: ggml_sycl_init() runs before common_params_parse()
    unsetenv("GGML_SYCL_FASTPATH_SPEC_TYPE");
    unsetenv("LLAMA_ARG_SPEC_TYPE");
    unsetenv("GGML_SYCL_FASTPATH_ARCH");
    unsetenv("UNSLOTH_DRAFT_UBATCH_AUTO");
    setenv("GGML_SYCL_FASTPATH_AUTO", "1", 1);
    setenv("GGML_SYCL_FASTPATH_REPORT", "0", 1);
    ggml_sycl_fastpath_state st;
    ggml_sycl_fastpath_init_and_apply(st);
    CHECK(ggml_sycl_fastpath_active_shims().empty());

    // common_params_parse() later sets GGML_SYCL_FASTPATH_SPEC_TYPE=draft-dflash2
    setenv("GGML_SYCL_FASTPATH_SPEC_TYPE", "draft-dflash2", 1);
    ggml_sycl_graph_traits tr;
    tr.n_devices = 2; tr.has_xmx = true; tr.has_moe = true;
    CHECK(ggml_sycl_fastpath_apply_graph_traits(tr, st));
    CHECK(ggml_sycl_fastpath_active_shims().size() == 1);
    CHECK(ggml_sycl_fastpath_active_shims()[0] == "shim_dflash2_draft");
    CHECK(std::getenv("UNSLOTH_DRAFT_UBATCH_AUTO") != nullptr);
}


static void test_matmul_cache_registry_wiring_and_disable() {
    CHECK(GGML_SYCL_MATMUL_CACHE_MAX_ENTRIES == 4096);

    // AUTO=0 without explicit env -> matmul_cache stays 0 (strict no-op)
    unsetenv("GGML_SYCL_MATMUL_CACHE");
    unsetenv("GGML_SYCL_OP_DISABLE");
    setenv("GGML_SYCL_FASTPATH_AUTO", "0", 1);
    setenv("GGML_SYCL_FASTPATH_REPORT", "0", 1);
    ggml_sycl_fastpath_state st0;
    ggml_sycl_fastpath_init_and_apply(st0);
    CHECK(st0.matmul_cache == 0 && ggml_sycl_fastpath_matmul_cache() == 0);

    // Explicit GGML_SYCL_MATMUL_CACHE=1 works even with AUTO=0
    setenv("GGML_SYCL_MATMUL_CACHE", "1", 1);
    ggml_sycl_fastpath_state st_exp;
    ggml_sycl_fastpath_init_and_apply(st_exp);
    CHECK(st_exp.matmul_cache == 1 && ggml_sycl_fastpath_matmul_cache() == 1);

    // AUTO=1 promotes matmul_cache=1 when not disabled or overridden
    unsetenv("GGML_SYCL_MATMUL_CACHE");
    setenv("GGML_SYCL_FASTPATH_AUTO", "1", 1);
    ggml_sycl_fastpath_state st1;
    ggml_sycl_fastpath_init_and_apply(st1);
    ggml_sycl_graph_traits tr;
    tr.n_devices = 2; tr.has_xmx = true; tr.has_moe = true;
    CHECK(ggml_sycl_fastpath_apply_graph_traits(tr, st1));
    CHECK(st1.matmul_cache == 1 && ggml_sycl_fastpath_matmul_cache() == 1);

    // Explicit GGML_SYCL_MATMUL_CACHE=0 is never overwritten by AUTO=1
    setenv("GGML_SYCL_MATMUL_CACHE", "0", 1);
    ggml_sycl_fastpath_state st_off;
    ggml_sycl_fastpath_init_and_apply(st_off);
    CHECK(ggml_sycl_fastpath_apply_graph_traits(tr, st_off));
    CHECK(st_off.matmul_cache == 0 && ggml_sycl_fastpath_matmul_cache() == 0);

    // Per-op safe downgrade GGML_SYCL_OP_DISABLE=matmul_cache forces 0 even under AUTO=1
    unsetenv("GGML_SYCL_MATMUL_CACHE");
    setenv("GGML_SYCL_OP_DISABLE", "matmul_cache", 1);
    ggml_sycl_fastpath_state st_dis;
    ggml_sycl_fastpath_init_and_apply(st_dis);
    CHECK(ggml_sycl_fastpath_apply_graph_traits(tr, st_dis));
    CHECK(st_dis.matmul_cache == 0 && ggml_sycl_fastpath_matmul_cache() == 0);
    const std::string j = ggml_sycl_fastpath_format_report_json(
        true, ggml_sycl_fastpath_disabled_mask(), st_dis, {});
    CHECK(j.find("\"disabled\":[\"matmul_cache\"]") != std::string::npos);
    CHECK(j.find("\"matmul_cache\":0") != std::string::npos);
    unsetenv("GGML_SYCL_OP_DISABLE");
}

static void test_wide_residual_and_relu_sqr_promotion() {
    unsetenv("GGML_SYCL_HC_FUSED");
    unsetenv("GGML_SYCL_RELU_SQR_FUSED");
    unsetenv("GGML_SYCL_GRAPH_MULTIGPU");
    unsetenv("GGML_SYCL_OP_DISABLE");
    setenv("GGML_SYCL_FASTPATH_AUTO", "1", 1);

    ggml_sycl_fastpath_state st;
    ggml_sycl_fastpath_init_and_apply(st);
    ggml_sycl_graph_traits tr;
    tr.n_devices = 2;
    tr.has_xmx = true;
    tr.has_moe = true;
    tr.has_wide_residual = true;
    tr.has_relu_sqr_clamp = true;
    CHECK(ggml_sycl_fastpath_apply_graph_traits(tr, st));
    CHECK(st.hc_fused == 1);
    CHECK(st.relu_sqr_fused == 1);
    CHECK(st.graph_multigpu == 0);

    setenv("GGML_SYCL_OP_DISABLE", "hc_fused,relu_sqr_fused,sycl_graph_multigpu", 1);
    ggml_sycl_fastpath_state st_dis;
    st_dis.graph_multigpu = 1;
    ggml_sycl_fastpath_init_and_apply(st_dis);
    CHECK(ggml_sycl_fastpath_apply_graph_traits(tr, st_dis));
    CHECK(st_dis.hc_fused == 0);
    CHECK(st_dis.relu_sqr_fused == 0);
    CHECK(st_dis.graph_multigpu == 0);
    const std::string j = ggml_sycl_fastpath_format_report_json(
        true, ggml_sycl_fastpath_disabled_mask(), st_dis, {});
    CHECK(j.find("\"relu_sqr_fused\":0") != std::string::npos);
    CHECK(j.find("\"sycl_graph_multigpu\":0") != std::string::npos);
    unsetenv("GGML_SYCL_OP_DISABLE");
}

static void test_fattn_576_gqa_ratio_guard() {
    CHECK(!ggml_sycl_fattn_576_gqa_supported(-4));
    CHECK(!ggml_sycl_fattn_576_gqa_supported(0));
    CHECK(!ggml_sycl_fattn_576_gqa_supported(1));
    CHECK(!ggml_sycl_fattn_576_gqa_supported(2));
    CHECK(!ggml_sycl_fattn_576_gqa_supported(3));
    CHECK(ggml_sycl_fattn_576_gqa_supported(4));
    CHECK(!ggml_sycl_fattn_576_gqa_supported(5));
    CHECK(!ggml_sycl_fattn_576_gqa_supported(6));
    CHECK(ggml_sycl_fattn_576_gqa_supported(8));
    CHECK(ggml_sycl_fattn_576_gqa_supported(16));
}

int main() {
    test_parse_empty_and_null();
    test_parse_single_multi_and_unknown();
    test_parse_all();
    test_apply_per_op_downgrade();
    test_report_json();
    test_promote_auto_zero_is_noop();
    test_promote_1gpu_dense_q8_0();
    test_promote_2gpu_moe_traits();
    test_explicit_env_and_disable_precedence();
    test_init_and_apply_graph_traits_end_to_end();
    test_global_default_cache_ram_sizing();
    test_global_default_draft_sampling();
    test_verify_once_q8_0_kv_policy();
    test_compat_shims_selection();
    test_runtime_shim_wiring();
    test_delayed_shim_refresh_on_graph_promote();
    test_matmul_cache_registry_wiring_and_disable();
    test_wide_residual_and_relu_sqr_promotion();
    test_fattn_576_gqa_ratio_guard();
    std::printf("test-sycl-fastpath: ALL 19 TESTS PASSED (%d checks executed)\n", g_checks_run);
    return 0;
}
