#include "fastpath.hpp"
#include "compat_shims/compat_shims.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace {

struct fp_op_entry {
    const char *          name;
    const char *          env_name;
    ggml_sycl_fastpath_op bit;
};

static constexpr fp_op_entry k_fp_ops[] = {
    { "dense_esimd",      "GGML_SYCL_ENABLE_ESIMD",     GGML_SYCL_FP_DENSE_ESIMD      },
    { "xmx_esimd",        "GGML_SYCL_ENABLE_XMX_ESIMD", GGML_SYCL_FP_XMX_ESIMD        },
    { "mmid_esimd",       "GGML_SYCL_MMID_ESIMD",       GGML_SYCL_FP_MMID_ESIMD       },
    { "mmid_glu_fused",   "GGML_SYCL_MMID_GLU_FUSED",   GGML_SYCL_FP_MMID_GLU_FUSED   },
    { "mmid_grouped",     "GGML_SYCL_MMID_GROUPED",     GGML_SYCL_FP_MMID_GROUPED     },
    { "moe_fast_v2",      "GGML_SYCL_MOE_FAST_V2",      GGML_SYCL_FP_MOE_FAST_V2      },
    { "q8_1_cache",       "GGML_SYCL_Q8_1_CACHE",       GGML_SYCL_FP_Q8_1_CACHE       },
    { "f32_mmv_fast",     "GGML_SYCL_F32_MMV_FAST",     GGML_SYCL_FP_F32_MMV_FAST     },
    { "fa_dpas",          "GGML_SYCL_FA_DPAS",          GGML_SYCL_FP_FA_DPAS          },
    { "sparse_fa",        "GGML_SYCL_SPARSE_FA",        GGML_SYCL_FP_SPARSE_FA        },
    { "indexer_dpas",     "GGML_SYCL_INDEXER_DPAS",     GGML_SYCL_FP_INDEXER_DPAS     },
    { "hc_fused",         "GGML_SYCL_HC_FUSED",         GGML_SYCL_FP_HC_FUSED         },
    { "sycl_graph",       "GGML_SYCL_ENABLE_GRAPH",     GGML_SYCL_FP_SYCL_GRAPH       },
    { "async_h2d",        "GGML_SYCL_ASYNC_H2D",        GGML_SYCL_FP_ASYNC_H2D        },
    { "async_event_wait", "GGML_SYCL_ASYNC_EVENT_WAIT", GGML_SYCL_FP_ASYNC_EVENT_WAIT },
    { "comm_device_wait", "GGML_SYCL_COMM_DEVICE_WAIT", GGML_SYCL_FP_COMM_DEVICE_WAIT },
    { "q8_0_wide_ncols",  "GGML_SYCL_MMVQ_WIDE",        GGML_SYCL_FP_Q8_0_WIDE_NCOLS  },
    { "q8_0_kv",          "GGML_SYCL_Q8_0_KV",          GGML_SYCL_FP_Q8_0_KV          },
    { "matmul_cache",     "GGML_SYCL_MATMUL_CACHE",     GGML_SYCL_FP_MATMUL_CACHE     },
    { "relu_sqr_fused",   "GGML_SYCL_RELU_SQR_FUSED",   GGML_SYCL_FP_RELU_SQR_FUSED   },
    { "sycl_graph_multigpu", "GGML_SYCL_GRAPH_MULTIGPU", GGML_SYCL_FP_GRAPH_MULTIGPU   },
};

static bool     g_fp_auto_enabled       = false;
static bool     g_fp_report_enabled     = false;
static uint64_t g_fp_disabled_mask      = GGML_SYCL_FP_NONE;
static uint64_t g_fp_explicit_env_mask  = GGML_SYCL_FP_NONE;
static int      g_fp_moe_fast_v2        = 0;
static int      g_fp_q8_0_wide_ncols    = 0;
static int      g_fp_matmul_cache       = 0;
static std::vector<std::string> g_fp_active_shims;

static std::string to_lower_trim(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\"' || c == '\\') {
            out.push_back('\\');
        }
        if (static_cast<unsigned char>(c) >= 0x20) {
            out.push_back(c);
        }
    }
    return out;
}

static int read_env_flag(const char * name, int def_val) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def_val;
    }
    return std::atoi(v);
}

static uint64_t detect_explicit_env_mask() {
    uint64_t mask = GGML_SYCL_FP_NONE;
    for (const auto & e : k_fp_ops) {
        const char * v = std::getenv(e.env_name);
        if (v && *v) {
            mask |= static_cast<uint64_t>(e.bit);
        }
    }
    return mask;
}

static inline bool can_promote(ggml_sycl_fastpath_op op, uint64_t explicit_env_mask, uint64_t disable_mask) {
    const uint64_t bit = static_cast<uint64_t>(op);
    return ((explicit_env_mask | disable_mask) & bit) == 0;
}

} // namespace

uint64_t ggml_sycl_fastpath_parse_disable_mask(
    const char * env_val,
    std::vector<std::string> * unknown_out) {
    if (!env_val || !*env_val) {
        return GGML_SYCL_FP_NONE;
    }
    uint64_t mask = GGML_SYCL_FP_NONE;
    std::string cur;
    auto flush_token = [&]() {
        const std::string tok = to_lower_trim(cur);
        cur.clear();
        if (tok.empty()) {
            return;
        }
        if (tok == "all" || tok == "*") {
            mask |= GGML_SYCL_FP_ALL;
            return;
        }
        for (const auto & e : k_fp_ops) {
            if (tok == e.name) {
                mask |= static_cast<uint64_t>(e.bit);
                return;
            }
        }
        if (unknown_out) {
            unknown_out->push_back(tok);
        }
    };

    for (const char * p = env_val; *p; ++p) {
        if (*p == ',' || *p == ';' || std::isspace(static_cast<unsigned char>(*p))) {
            flush_token();
        } else {
            cur.push_back(*p);
        }
    }
    flush_token();
    return mask;
}

void ggml_sycl_fastpath_apply_disable_mask(
    uint64_t disable_mask,
    ggml_sycl_fastpath_state & state) {
    if (disable_mask == GGML_SYCL_FP_NONE) {
        return;
    }
    if (disable_mask & GGML_SYCL_FP_DENSE_ESIMD)      { state.enable_esimd     = 0; }
    if (disable_mask & GGML_SYCL_FP_XMX_ESIMD)        { state.enable_xmx_esimd = 0; }
    if (disable_mask & GGML_SYCL_FP_MMID_ESIMD)       { state.mmid_esimd       = 0; }
    if (disable_mask & GGML_SYCL_FP_MMID_GLU_FUSED)   { state.mmid_glu_fused   = 0; }
    if (disable_mask & GGML_SYCL_FP_MMID_GROUPED)     { state.mmid_grouped     = 0; }
    if (disable_mask & GGML_SYCL_FP_MOE_FAST_V2)      { state.moe_fast_v2      = 0; }
    if (disable_mask & GGML_SYCL_FP_Q8_1_CACHE)       { state.q8_1_cache       = 0; }
    if (disable_mask & GGML_SYCL_FP_F32_MMV_FAST)     { state.f32_mmv_fast     = 0; }
    if (disable_mask & GGML_SYCL_FP_FA_DPAS)          { state.fa_dpas          = 0; }
    if (disable_mask & GGML_SYCL_FP_SPARSE_FA)        { state.sparse_fa        = 0; }
    if (disable_mask & GGML_SYCL_FP_INDEXER_DPAS)     { state.indexer_dpas     = 0; }
    if (disable_mask & GGML_SYCL_FP_HC_FUSED)         { state.hc_fused         = 0; }
    if (disable_mask & GGML_SYCL_FP_SYCL_GRAPH)       { state.enable_graph     = 0; }
    if (disable_mask & GGML_SYCL_FP_ASYNC_H2D)        { state.async_h2d        = 0; }
    if (disable_mask & GGML_SYCL_FP_ASYNC_EVENT_WAIT) { state.async_event_wait = 0; }
    if (disable_mask & GGML_SYCL_FP_COMM_DEVICE_WAIT) { state.comm_device_wait = 0; }
    if (disable_mask & GGML_SYCL_FP_Q8_0_WIDE_NCOLS)  { state.q8_0_wide_ncols  = 0; }
    if (disable_mask & GGML_SYCL_FP_MATMUL_CACHE)     { state.matmul_cache     = 0; }
    if (disable_mask & GGML_SYCL_FP_RELU_SQR_FUSED)   { state.relu_sqr_fused   = 0; }
    if (disable_mask & GGML_SYCL_FP_GRAPH_MULTIGPU)   { state.graph_multigpu   = 0; }
}

void ggml_sycl_fastpath_promote_for_traits(
    bool auto_enabled,
    const ggml_sycl_graph_traits & traits,
    uint64_t explicit_env_mask,
    uint64_t disable_mask,
    ggml_sycl_fastpath_state & state) {
    // Strictly a no-op when GGML_SYCL_FASTPATH_AUTO=0 (default).
    if (!auto_enabled) {
        return;
    }

    // 0. Host-side oneDNN matmul primitive cache (pure host PD cache, zero numeric impact).
    if (can_promote(GGML_SYCL_FP_MATMUL_CACHE, explicit_env_mask, disable_mask)) {
        state.matmul_cache = 1;
    }

    // 1. Async host/device overlap (and inter-GPU comm wait on multi-GPU).
    if (can_promote(GGML_SYCL_FP_ASYNC_H2D, explicit_env_mask, disable_mask)) {
        state.async_h2d = 1;
    }
    if (can_promote(GGML_SYCL_FP_ASYNC_EVENT_WAIT, explicit_env_mask, disable_mask)) {
        state.async_event_wait = 1;
    }
    if (traits.n_devices > 1 && can_promote(GGML_SYCL_FP_COMM_DEVICE_WAIT, explicit_env_mask, disable_mask)) {
        state.comm_device_wait = 1;
    }

    // 2. Dense & quantized MMVQ / ESIMD fast paths on XMX-capable Xe2 GPUs.
    if (traits.has_xmx && (traits.has_dense_mm || traits.has_moe)) {
        if (can_promote(GGML_SYCL_FP_DENSE_ESIMD, explicit_env_mask, disable_mask)) {
            state.enable_esimd = 1;
        }
        if (can_promote(GGML_SYCL_FP_XMX_ESIMD, explicit_env_mask, disable_mask)) {
            state.enable_xmx_esimd = 1;
        }
        if (can_promote(GGML_SYCL_FP_Q8_1_CACHE, explicit_env_mask, disable_mask)) {
            state.q8_1_cache = 1;
        }
        if (can_promote(GGML_SYCL_FP_F32_MMV_FAST, explicit_env_mask, disable_mask)) {
            state.f32_mmv_fast = 1;
        }
    }
    if (traits.has_q8_0_dense && can_promote(GGML_SYCL_FP_Q8_0_WIDE_NCOLS, explicit_env_mask, disable_mask)) {
        state.q8_0_wide_ncols = 1;
    }

    // 3. MoE (MUL_MAT_ID) trait-dispatched fast paths (zero hard-coded model names).
    if (traits.has_moe) {
        if (can_promote(GGML_SYCL_FP_MMID_GLU_FUSED, explicit_env_mask, disable_mask)) {
            state.mmid_glu_fused = 1;
        }
        if (can_promote(GGML_SYCL_FP_MMID_GROUPED, explicit_env_mask, disable_mask)) {
            state.mmid_grouped = 3;
        }
        if (can_promote(GGML_SYCL_FP_MOE_FAST_V2, explicit_env_mask, disable_mask)) {
            int v2 = 0;
            if (traits.has_iq3_xxs_moe) { v2 |= 1; }
            if (traits.has_iq4_nl_moe)  { v2 |= 2; }
            if (traits.has_q2_0_moe)    { v2 |= 4; }
            if (v2 != 0) {
                state.moe_fast_v2 = v2;
            }
        }
    }

    // 3b. Architecture-agnostic activation & wide-residual graph fusions.
    if (traits.has_relu_sqr_clamp && can_promote(GGML_SYCL_FP_RELU_SQR_FUSED, explicit_env_mask, disable_mask)) {
        state.relu_sqr_fused = 1;
    }
    if (traits.has_wide_residual && can_promote(GGML_SYCL_FP_HC_FUSED, explicit_env_mask, disable_mask)) {
        state.hc_fused = 1;
    }

    // 4. Single-GPU SYCL graph capture when 1 device is active and per-op profiling is off.
    if (traits.n_devices == 1 && !traits.op_profile_on &&
        can_promote(GGML_SYCL_FP_SYCL_GRAPH, explicit_env_mask, disable_mask)) {
        state.enable_graph = 1;
    }

    // Final safety guarantee: disabled ops are always 0.
    ggml_sycl_fastpath_apply_disable_mask(disable_mask, state);
}

std::string ggml_sycl_fastpath_format_report_json(
    bool auto_enabled,
    uint64_t disable_mask,
    const ggml_sycl_fastpath_state & state,
    const std::vector<std::string> & active_shims) {
    std::ostringstream os;
    os << "{\"auto\":" << (auto_enabled ? "true" : "false") << ",\"disabled\":[";
    bool first = true;
    for (const auto & e : k_fp_ops) {
        if (disable_mask & static_cast<uint64_t>(e.bit)) {
            if (!first) { os << ","; }
            os << "\"" << e.name << "\"";
            first = false;
        }
    }
    os << "],\"active\":{"
       << "\"dense_esimd\":"      << state.enable_esimd     << ","
       << "\"xmx_esimd\":"        << state.enable_xmx_esimd << ","
       << "\"mmid_esimd\":"       << state.mmid_esimd       << ","
       << "\"mmid_glu_fused\":"   << state.mmid_glu_fused   << ","
       << "\"mmid_grouped\":"     << state.mmid_grouped     << ","
       << "\"moe_fast_v2\":"      << state.moe_fast_v2      << ","
       << "\"q8_1_cache\":"       << state.q8_1_cache       << ","
       << "\"f32_mmv_fast\":"     << state.f32_mmv_fast     << ","
       << "\"fa_dpas\":"          << state.fa_dpas          << ","
       << "\"sparse_fa\":"        << state.sparse_fa        << ","
       << "\"indexer_dpas\":"     << state.indexer_dpas     << ","
       << "\"hc_fused\":"         << state.hc_fused         << ","
       << "\"sycl_graph\":"       << state.enable_graph     << ","
       << "\"async_h2d\":"        << state.async_h2d        << ","
       << "\"async_event_wait\":" << state.async_event_wait << ","
       << "\"comm_device_wait\":" << state.comm_device_wait << ","
       << "\"q8_0_wide_ncols\":"  << state.q8_0_wide_ncols  << ","
       << "\"matmul_cache\":"     << state.matmul_cache     << ","
       << "\"relu_sqr_fused\":"   << state.relu_sqr_fused   << ","
       << "\"sycl_graph_multigpu\":" << state.graph_multigpu
       << "},\"shims\":[";
    for (size_t i = 0; i < active_shims.size(); ++i) {
        if (i > 0) { os << ","; }
        os << "\"" << json_escape(active_shims[i]) << "\"";
    }
    os << "]}";
    return os.str();
}

void ggml_sycl_fastpath_init_and_apply(ggml_sycl_fastpath_state & state) {
    g_fp_auto_enabled      = read_env_flag("GGML_SYCL_FASTPATH_AUTO", 0) != 0;
    g_fp_report_enabled    = read_env_flag("GGML_SYCL_FASTPATH_REPORT", 0) != 0;
    g_fp_explicit_env_mask = detect_explicit_env_mask();

    std::vector<std::string> unknown;
    g_fp_disabled_mask = ggml_sycl_fastpath_parse_disable_mask(
        std::getenv("GGML_SYCL_OP_DISABLE"), &unknown);
    for (const auto & u : unknown) {
        std::fprintf(stderr, "ggml_sycl_fastpath: ignoring unknown GGML_SYCL_OP_DISABLE op '%s'\n", u.c_str());
    }

    state.moe_fast_v2  = read_env_flag("GGML_SYCL_MOE_FAST_V2", state.moe_fast_v2);
    state.matmul_cache = read_env_flag("GGML_SYCL_MATMUL_CACHE", state.matmul_cache);
    ggml_sycl_fastpath_apply_disable_mask(g_fp_disabled_mask, state);
    g_fp_moe_fast_v2     = state.moe_fast_v2;
    g_fp_q8_0_wide_ncols = state.q8_0_wide_ncols;
    g_fp_matmul_cache    = state.matmul_cache;

    g_fp_active_shims.clear();
    if (g_fp_auto_enabled) {
        // Apply Xe2 Level Zero driver defaults without overwriting explicit user env vars
        setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1", 0);
        setenv("UR_L0_DEVICE_SCOPE_EVENTS", "2", 0);
        setenv("UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH", "1", 0);
        const char * spec_env = std::getenv("GGML_SYCL_FASTPATH_SPEC_TYPE");
        if (!spec_env || !*spec_env) {
            spec_env = std::getenv("LLAMA_ARG_SPEC_TYPE");
        }
        const char * arch_env = std::getenv("GGML_SYCL_FASTPATH_ARCH");
        g_fp_active_shims = ggml_sycl_fastpath_apply_runtime_shims(true, spec_env, arch_env);
    }

    if (g_fp_report_enabled) {
        const std::string json = ggml_sycl_fastpath_format_report_json(
            g_fp_auto_enabled, g_fp_disabled_mask, state, g_fp_active_shims);
        std::fprintf(stderr, "[SYCL_FASTPATH_REPORT] %s\n", json.c_str());
        std::fflush(stderr);
    }
}

bool ggml_sycl_fastpath_apply_graph_traits(
    const ggml_sycl_graph_traits & traits,
    ggml_sycl_fastpath_state & state) {
    if (!g_fp_auto_enabled) {
        return false;
    }
    ggml_sycl_fastpath_promote_for_traits(
        g_fp_auto_enabled, traits, g_fp_explicit_env_mask, g_fp_disabled_mask, state);
    g_fp_moe_fast_v2     = state.moe_fast_v2;
    g_fp_q8_0_wide_ncols = state.q8_0_wide_ncols;
    g_fp_matmul_cache    = state.matmul_cache;
    if (g_fp_active_shims.empty()) {
        const char * spec_env = std::getenv("GGML_SYCL_FASTPATH_SPEC_TYPE");
        if (!spec_env || !*spec_env) {
            spec_env = std::getenv("LLAMA_ARG_SPEC_TYPE");
        }
        const char * arch_env = std::getenv("GGML_SYCL_FASTPATH_ARCH");
        g_fp_active_shims = ggml_sycl_fastpath_apply_runtime_shims(true, spec_env, arch_env);
    }
    if (g_fp_report_enabled) {
        const std::string json = ggml_sycl_fastpath_format_report_json(
            g_fp_auto_enabled, g_fp_disabled_mask, state, g_fp_active_shims);
        std::fprintf(stderr, "[SYCL_FASTPATH_PROMOTE] %s\n", json.c_str());
        std::fflush(stderr);
    }
    return true;
}

bool ggml_sycl_fastpath_op_disabled(ggml_sycl_fastpath_op op) {
    return (g_fp_disabled_mask & static_cast<uint64_t>(op)) != 0;
}

bool ggml_sycl_fastpath_auto_enabled() {
    return g_fp_auto_enabled;
}

uint64_t ggml_sycl_fastpath_disabled_mask() {
    return g_fp_disabled_mask;
}

uint64_t ggml_sycl_fastpath_explicit_env_mask() {
    return g_fp_explicit_env_mask;
}

int ggml_sycl_fastpath_moe_fast_v2() {
    return g_fp_moe_fast_v2;
}

int ggml_sycl_fastpath_q8_0_wide_ncols() {
    return g_fp_q8_0_wide_ncols;
}

int ggml_sycl_fastpath_matmul_cache() {
    return g_fp_matmul_cache;
}

int ggml_sycl_fastpath_recommend_cache_ram_mib(int avail_ram_mib) {
    if (avail_ram_mib <= 0) {
        return 1024;
    }
    const int quarter = avail_ram_mib / 4;
    return std::clamp(quarter, 1024, 12288);
}

const char * ggml_sycl_fastpath_recommend_draft_sampling(const char * spec_type) {
    if (!spec_type || !*spec_type) {
        return "greedy";
    }
    const std::string st = to_lower_trim(spec_type);
    if (st.empty() || st == "none" || st == "off" || st == "0") {
        return "greedy";
    }
    return "probabilistic";
}

const char * ggml_sycl_fastpath_recommend_kv_type(
    bool auto_enabled,
    bool calibrated_q8_0_pass,
    uint64_t disable_mask) {
    if (auto_enabled && calibrated_q8_0_pass && (disable_mask & GGML_SYCL_FP_Q8_0_KV) == 0) {
        return "q8_0";
    }
    return "f16";
}

const std::vector<std::string> & ggml_sycl_fastpath_active_shims() {
    return g_fp_active_shims;
}

std::vector<std::string> ggml_sycl_fastpath_apply_runtime_shims(
    bool auto_enabled,
    const char * spec_type,
    const char * arch_name) {
    if (!auto_enabled) {
        return {};
    }
    ggml_sycl_compat::shim_query q;
    if (spec_type && *spec_type) { q.spec_type = spec_type; }
    if (arch_name && *arch_name) { q.arch_name = arch_name; }
    const auto specs = ggml_sycl_compat::select_compat_shims(q);
    std::vector<std::string> names;
    names.reserve(specs.size());
    for (const auto & sp : specs) {
        names.emplace_back(sp.name);
        for (const auto & kv : sp.env_defaults) {
            setenv(kv.first.c_str(), kv.second.c_str(), 0); // never overwrite explicit user env
        }
    }
    return names;
}
