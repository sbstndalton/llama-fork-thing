#ifndef GGML_SYCL_FASTPATH_HPP
#define GGML_SYCL_FASTPATH_HPP

#include <cstdint>
#include <string>
#include <vector>

// Bitmask of SYCL fast-path ops that can be auto-promoted (when GGML_SYCL_FASTPATH_AUTO=1)
// or individually downgraded via GGML_SYCL_OP_DISABLE=<comma-list> by the #3839 calibration runner.
enum ggml_sycl_fastpath_op : uint64_t {
    GGML_SYCL_FP_NONE             = 0,
    GGML_SYCL_FP_DENSE_ESIMD      = 1ULL << 0,
    GGML_SYCL_FP_XMX_ESIMD        = 1ULL << 1,
    GGML_SYCL_FP_MMID_ESIMD       = 1ULL << 2,
    GGML_SYCL_FP_MMID_GLU_FUSED   = 1ULL << 3,
    GGML_SYCL_FP_MMID_GROUPED     = 1ULL << 4,
    GGML_SYCL_FP_MOE_FAST_V2      = 1ULL << 5,
    GGML_SYCL_FP_Q8_1_CACHE       = 1ULL << 6,
    GGML_SYCL_FP_F32_MMV_FAST     = 1ULL << 7,
    GGML_SYCL_FP_FA_DPAS          = 1ULL << 8,
    GGML_SYCL_FP_SPARSE_FA        = 1ULL << 9,
    GGML_SYCL_FP_INDEXER_DPAS     = 1ULL << 10,
    GGML_SYCL_FP_HC_FUSED         = 1ULL << 11,
    GGML_SYCL_FP_SYCL_GRAPH       = 1ULL << 12,
    GGML_SYCL_FP_ASYNC_H2D        = 1ULL << 13,
    GGML_SYCL_FP_ASYNC_EVENT_WAIT = 1ULL << 14,
    GGML_SYCL_FP_COMM_DEVICE_WAIT = 1ULL << 15,
    GGML_SYCL_FP_Q8_0_WIDE_NCOLS  = 1ULL << 16,
    GGML_SYCL_FP_Q8_0_KV          = 1ULL << 17,
    GGML_SYCL_FP_MATMUL_CACHE     = 1ULL << 18,
    GGML_SYCL_FP_RELU_SQR_FUSED   = 1ULL << 19,
    GGML_SYCL_FP_GRAPH_MULTIGPU   = 1ULL << 20,
    GGML_SYCL_FP_ALL              = (1ULL << 21) - 1ULL,
};

// Every field below is wired to a live ggml-sycl global or runtime accessor (no dead fields).
struct ggml_sycl_fastpath_state {
    int enable_esimd      = 1;
    int enable_xmx_esimd  = 1;
    int mmid_esimd        = 1;
    int mmid_glu_fused    = 0;
    int mmid_grouped      = 0;
    int moe_fast_v2       = 0;
    int q8_1_cache        = 0;
    int f32_mmv_fast      = 0;
    int fa_dpas           = 1;
    int sparse_fa         = 0;
    int indexer_dpas      = 0;
    int hc_fused          = 0;
    int enable_graph      = 0;
    int async_h2d         = 0;
    int async_event_wait  = 0;
    int comm_device_wait  = 0;
    int q8_0_wide_ncols   = 0;
    int matmul_cache      = 0;
    int relu_sqr_fused    = 0;
    int graph_multigpu    = 0;
};

// Bound on host oneDNN matmul / int8_matmul primitive caches per ggml_backend_sycl_context.
static constexpr size_t GGML_SYCL_MATMUL_CACHE_MAX_ENTRIES = 4096;

// FlashAttention 576x512 GQA dispatch requires a positive multiple-of-4 GQA ratio.
inline bool ggml_sycl_fattn_576_gqa_supported(int gqa_ratio) {
    return gqa_ratio > 0 && (gqa_ratio % 4 == 0);
}

// Model-agnostic hardware & graph traits inspected at compute time (zero hard-coded model names).
struct ggml_sycl_graph_traits {
    int  n_devices        = 1;
    bool has_xmx          = false;
    bool op_profile_on    = false;
    bool has_dense_mm     = false;
    bool has_moe          = false;
    bool has_iq3_xxs_moe  = false;
    bool has_iq4_nl_moe   = false;
    bool has_q2_0_moe     = false;
    bool has_q8_0_dense        = false;
    bool has_wide_residual     = false;
    bool has_relu_sqr_clamp    = false;
};

// Parse GGML_SYCL_OP_DISABLE string (comma/semicolon/whitespace-separated op names, case-insensitive).
// Recognizes "all" to set GGML_SYCL_FP_ALL. Unknown names are optionally collected in unknown_out.
uint64_t ggml_sycl_fastpath_parse_disable_mask(
    const char * env_val,
    std::vector<std::string> * unknown_out = nullptr);

// Apply per-op safe downgrade: zeroes ONLY the ops whose bits are set in disable_mask.
void ggml_sycl_fastpath_apply_disable_mask(
    uint64_t disable_mask,
    ggml_sycl_fastpath_state & state);

// Trait/shape-based fast-path promotion (pure, deterministic, 100% no-op when !auto_enabled).
// Never overrides ops explicitly set via env (explicit_env_mask) or disabled via disable_mask.
void ggml_sycl_fastpath_promote_for_traits(
    bool auto_enabled,
    const ggml_sycl_graph_traits & traits,
    uint64_t explicit_env_mask,
    uint64_t disable_mask,
    ggml_sycl_fastpath_state & state);

// Format a deterministic single-line JSON report for #3839 calibration ingestion.
std::string ggml_sycl_fastpath_format_report_json(
    bool auto_enabled,
    uint64_t disable_mask,
    const ggml_sycl_fastpath_state & state,
    const std::vector<std::string> & active_shims);

// Initialize fastpath registry from env (GGML_SYCL_FASTPATH_AUTO, GGML_SYCL_OP_DISABLE,
// GGML_SYCL_FASTPATH_REPORT), record explicit user env overrides, apply disable_mask, and emit report if requested.
void ggml_sycl_fastpath_init_and_apply(ggml_sycl_fastpath_state & state);

// Apply trait-based auto-promotion using stored auto/explicit/disable masks and emit report if requested.
// Returns true if promotion ran (i.e., AUTO=1), false if no-op (AUTO=0).
bool ggml_sycl_fastpath_apply_graph_traits(
    const ggml_sycl_graph_traits & traits,
    ggml_sycl_fastpath_state & state);

// O(1) runtime queries populated by init & graph-trait promotion.
bool     ggml_sycl_fastpath_op_disabled(ggml_sycl_fastpath_op op);
bool     ggml_sycl_fastpath_auto_enabled();
uint64_t ggml_sycl_fastpath_disabled_mask();
uint64_t ggml_sycl_fastpath_explicit_env_mask();
int      ggml_sycl_fastpath_moe_fast_v2();
int      ggml_sycl_fastpath_q8_0_wide_ncols();
int      ggml_sycl_fastpath_matmul_cache();
const std::vector<std::string> & ggml_sycl_fastpath_active_shims();
std::vector<std::string> ggml_sycl_fastpath_apply_runtime_shims(bool auto_enabled, const char * spec_type, const char * arch_name);


// Global-default helpers (PR-C):
// Dynamic --cache-ram sizing from available host RAM: clamp(25% of avail_ram_mib, 1024, 12288).
int ggml_sycl_fastpath_recommend_cache_ram_mib(int avail_ram_mib);

// Probabilistic speculative sampling default when spec_type != "none" (Leviathan et al. lossless).
// Returns "probabilistic" when spec_type is active, else "greedy".
const char * ggml_sycl_fastpath_recommend_draft_sampling(const char * spec_type);

// Verify-once q8_0 KV cache policy: returns "q8_0" ONLY when auto_enabled && calibrated_q8_0_pass
// && !(disable_mask & GGML_SYCL_FP_Q8_0_KV); otherwise falls back safely to "f16".
const char * ggml_sycl_fastpath_recommend_kv_type(
    bool auto_enabled,
    bool calibrated_q8_0_pass,
    uint64_t disable_mask);

#endif // GGML_SYCL_FASTPATH_HPP
