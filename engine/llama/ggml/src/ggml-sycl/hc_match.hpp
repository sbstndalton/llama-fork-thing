#ifndef GGML_SYCL_HC_MATCH_HPP
#define GGML_SYCL_HC_MATCH_HPP

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <cstdint>
#include <algorithm>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

// Pure-graph pattern matchers for Hyper-Connections wide-residual write and read+RMSNorm+mul
// chains. Header-only with no SYCL runtime dependency so unit tests can exercise the exact
// production matchers on CPU-only build hosts.

static inline bool ggml_sycl_hc_is_view_or_noop(const ggml_tensor * node) {
    return ggml_is_empty(node) ||
           node->op == GGML_OP_RESHAPE ||
           node->op == GGML_OP_TRANSPOSE ||
           node->op == GGML_OP_VIEW ||
           node->op == GGML_OP_PERMUTE ||
           node->op == GGML_OP_NONE;
}

typedef bool (*ggml_sycl_hc_split_buf_fn)(ggml_backend_buffer_t buf);

struct ggml_sycl_hc_write_match {
    int                 skip;
    const ggml_tensor * mix;
    const ggml_tensor * streams;
    const ggml_tensor * w;
    const ggml_tensor * u;
    ggml_tensor *       dst;
    const ggml_tensor * mm_mix;
    const ggml_tensor * mm_upd;
};

static inline bool ggml_sycl_match_hc_write_impl(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_sycl_hc_write_match & m,
        ggml_sycl_hc_split_buf_fn is_split_buf = nullptr) {
    if (!cgraph || node_idx < 0 || node_idx >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm0 = cgraph->nodes[node_idx];
    if (!mm0 || mm0->op != GGML_OP_MUL_MAT || !mm0->src[0] || !mm0->src[1] ||
        !(mm0->flags & GGML_TENSOR_FLAG_COMPUTE) || mm0->view_src != nullptr) {
        return false;
    }
    int mm1_idx = -1;
    int add_idx = -1;
    for (int k = node_idx + 1; k < cgraph->n_nodes && k <= node_idx + 8; ++k) {
        const ggml_tensor * nk = cgraph->nodes[k];
        if (!nk) { return false; }
        if (ggml_sycl_hc_is_view_or_noop(nk)) {
            continue;
        }
        if (mm1_idx < 0) {
            if (nk->op != GGML_OP_MUL_MAT) { return false; }
            mm1_idx = k;
        } else {
            if (nk->op != GGML_OP_ADD) { return false; }
            add_idx = k;
            break;
        }
    }
    if (mm1_idx < 0 || add_idx < 0) {
        return false;
    }
    ggml_tensor * mm1 = cgraph->nodes[mm1_idx];
    ggml_tensor * add = cgraph->nodes[add_idx];
    if (!(mm1->flags & GGML_TENSOR_FLAG_COMPUTE) || mm1->view_src != nullptr ||
        !(add->flags & GGML_TENSOR_FLAG_COMPUTE) || add->view_src != nullptr) {
        return false;
    }
    if (!((add->src[0] == mm0 && add->src[1] == mm1) || (add->src[0] == mm1 && add->src[1] == mm0))) {
        return false;
    }
    if ((mm0->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    for (int k = node_idx + 1; k < cgraph->n_nodes; ++k) {
        if (k == add_idx) { continue; }
        const ggml_tensor * nk = cgraph->nodes[k];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (nk->src[j] == mm0 || nk->src[j] == mm1) {
                return false;
            }
        }
    }
    auto is_mix_mm = [](const ggml_tensor * mm) -> bool {
        const ggml_tensor * a = mm->src[0];
        const ggml_tensor * b = mm->src[1];
        return a && b && a->ne[0] == a->ne[1] && a->ne[0] >= 2 && a->ne[0] <= 8 &&
               a->ne[2] == 1 && a->ne[3] == 1 && b->ne[0] == a->ne[0] && b->ne[2] == 1 && b->ne[3] == 1 &&
               (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32) && b->type == GGML_TYPE_F32 &&
               ggml_is_contiguous(a) && ggml_is_contiguous(b);
    };
    auto is_upd_mm = [](const ggml_tensor * mm, int64_t S, int64_t N) -> bool {
        const ggml_tensor * a = mm->src[0];
        const ggml_tensor * b = mm->src[1];
        return a && b && a->ne[0] == 1 && a->ne[1] == S && a->ne[2] == 1 && a->ne[3] == 1 &&
               b->ne[0] == 1 && b->ne[1] == N && b->ne[2] == 1 && b->ne[3] == 1 &&
               (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32) && b->type == GGML_TYPE_F32 &&
               ggml_is_contiguous(a) && ggml_is_contiguous(b);
    };
    const ggml_tensor * mm_mix = nullptr;
    const ggml_tensor * mm_upd = nullptr;
    if (is_mix_mm(mm0) && is_upd_mm(mm1, mm0->src[0]->ne[0], mm0->src[1]->ne[1])) {
        mm_mix = mm0; mm_upd = mm1;
    } else if (is_mix_mm(mm1) && is_upd_mm(mm0, mm1->src[0]->ne[0], mm1->src[1]->ne[1])) {
        mm_mix = mm1; mm_upd = mm0;
    } else {
        return false;
    }
    if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
        add->ne[0] != mm_mix->src[0]->ne[0] || add->ne[1] != mm_mix->src[1]->ne[1] ||
        add->ne[2] != 1 || add->ne[3] != 1) {
        return false;
    }
    if (is_split_buf != nullptr &&
        ((mm_mix->src[0]->buffer && is_split_buf(mm_mix->src[0]->buffer)) ||
         (mm_upd->src[0]->buffer && is_split_buf(mm_upd->src[0]->buffer)))) {
        return false;
    }
    m = { add_idx - node_idx, mm_mix->src[0], mm_mix->src[1], mm_upd->src[0], mm_upd->src[1], add, mm_mix, mm_upd };
    return true;
}

struct ggml_sycl_hc_read_rms_norm_match {
    int                 skip;
    const ggml_tensor * w;
    const ggml_tensor * streams;
    const ggml_tensor * norm_w;
    ggml_tensor *       dst;
    float               eps;
    const ggml_tensor * mm;
};

// Matches Hyper-Connections stream-read + RMSNorm + weight multiply (opt-in, default OFF).
// Matcher is independent of SYCL_F32_DNNL_MIN_GEMM_FLOPS (16,777,216 FLOPs) since the fused
// kernel bypasses both oneMKL and oneDNN. Note: because the F32 K=S dot product in norm.cpp
// may differ by 0.5-1 ULP from oneMKL sgemm across long contexts, keep GGML_SYCL_HC_READ_FUSED=0
// in strict bit-exact presets.
//   mm  = MUL_MAT(w [S,1], streams [S, ncols*nrows])  -> [1, ncols*nrows] F32
//   rsh = RESHAPE(mm, [ncols, nrows]) (optional contiguous 0-offset view)
//   rn  = RMS_NORM(rsh, eps)                          -> [ncols, nrows] F32
//   mul = MUL(rn, norm_w [ncols, 1])                  -> [ncols, nrows] F32
static inline bool ggml_sycl_match_hc_read_rms_norm_impl(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_sycl_hc_read_rms_norm_match & m,
        ggml_sycl_hc_split_buf_fn is_split_buf = nullptr) {
    if (!cgraph || node_idx < 0 || node_idx >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[node_idx];
    if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1] ||
        !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) || mm->view_src != nullptr ||
        (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * w       = mm->src[0];
    const ggml_tensor * streams = mm->src[1];
    const int64_t S = w->ne[0];
    if (S < 2 || S > 8 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) || !ggml_is_contiguous(w)) {
        return false;
    }
    if (streams->ne[0] != S || streams->ne[1] <= 0 || streams->ne[2] != 1 || streams->ne[3] != 1 ||
        streams->type != GGML_TYPE_F32 || !ggml_is_contiguous(streams)) {
        return false;
    }
    if (mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
        mm->ne[0] != 1 || mm->ne[1] != streams->ne[1] || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }

    int rn_idx  = -1;
    int mul_idx = -1;
    for (int k = node_idx + 1; k < cgraph->n_nodes && k <= node_idx + 8; ++k) {
        const ggml_tensor * nk = cgraph->nodes[k];
        if (!nk) { return false; }
        if (ggml_sycl_hc_is_view_or_noop(nk)) {
            continue;
        }
        if (rn_idx < 0) {
            if (nk->op != GGML_OP_RMS_NORM) { return false; }
            rn_idx = k;
        } else {
            if (nk->op != GGML_OP_MUL) { return false; }
            mul_idx = k;
            break;
        }
    }
    if (rn_idx < 0 || mul_idx < 0) {
        return false;
    }

    const ggml_tensor * rn  = cgraph->nodes[rn_idx];
    ggml_tensor *       mul = cgraph->nodes[mul_idx];
    if (!(rn->flags & GGML_TENSOR_FLAG_COMPUTE) || rn->view_src != nullptr ||
        (rn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !(mul->flags & GGML_TENSOR_FLAG_COMPUTE) || mul->view_src != nullptr) {
        return false;
    }

    const ggml_tensor * rn_in = rn->src[0];
    if (!rn_in) {
        return false;
    }
    const ggml_tensor * rsh = nullptr;
    if (rn_in == mm) {
        rsh = nullptr;
    } else if (rn_in->op == GGML_OP_RESHAPE && rn_in->view_src == mm &&
               rn_in->view_offs == 0 && rn_in->type == GGML_TYPE_F32 &&
               ggml_is_contiguous(rn_in) && !(rn_in->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        rsh = rn_in;
    } else {
        return false;
    }

    const int64_t ncols = rn->ne[0];
    const int64_t nrows = rn->ne[1];
    if (ncols <= 0 || nrows <= 0 || rn->ne[2] != 1 || rn->ne[3] != 1 ||
        rn->type != GGML_TYPE_F32 || !ggml_is_contiguous(rn) ||
        ncols * nrows != streams->ne[1]) {
        return false;
    }

    float eps = 0.0f;
    std::memcpy(&eps, rn->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }

    const ggml_tensor * norm_w = nullptr;
    if (mul->src[0] == rn && mul->src[1] != nullptr) {
        norm_w = mul->src[1];
    } else if (mul->src[1] == rn && mul->src[0] != nullptr) {
        norm_w = mul->src[0];
    } else {
        return false;
    }
    if (norm_w == rn || norm_w == mm || (rsh && norm_w == rsh) ||
        norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
        norm_w->ne[0] != ncols || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }
    if (mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
        mul->ne[0] != ncols || mul->ne[1] != nrows || mul->ne[2] != 1 || mul->ne[3] != 1) {
        return false;
    }

    // Ensure no other node consumes mm, rsh, or rn (nor any other view of mm/rn).
    for (int k = node_idx + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * nk = cgraph->nodes[k];
        if (!nk) { continue; }
        if (nk == rsh || k == rn_idx || k == mul_idx) {
            continue;
        }
        if (nk->view_src == mm || nk->view_src == rn || (rsh && nk->view_src == rsh)) {
            return false;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (nk->src[j] == mm || nk->src[j] == rn || (rsh && nk->src[j] == rsh)) {
                return false;
            }
        }
    }

    if (is_split_buf != nullptr &&
        ((w->buffer && is_split_buf(w->buffer)) ||
         (streams->buffer && is_split_buf(streams->buffer)) ||
         (norm_w->buffer && is_split_buf(norm_w->buffer)))) {
        return false;
    }

    m = { mul_idx - node_idx, w, streams, norm_w, mul, eps, mm };
    return true;
}


// Bitwise IEEE-754 binary32 -> binary16 (round-to-nearest-even) -> binary32 helper.
// Compiler-proof against -fp-model=fast / IGC folding fpext(fptrunc(x, half), float) -> x,
// so fused F16 wide-residual kernels match unfused to_fp16_sycl + GEMM bit-for-bit.
static inline float ggml_sycl_round_f32_to_f16_rte(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign  = u & 0x80000000u;
    const uint32_t abs_u = u & 0x7fffffffu;
    uint32_t out_u = 0;
    if (abs_u >= 0x7f800000u) {
        return x; // Inf or NaN
    } else if (abs_u >= 0x477ff000u) {
        out_u = sign | 0x7f800000u; // >= 65520.0f rounds to +-Inf in IEEE binary16 RTE
    } else if (abs_u >= 0x38800000u) {
        const uint32_t bias = 0x00000fffu + ((abs_u >> 13) & 1u);
        out_u = sign | ((abs_u + bias) & 0xffffe000u);
    } else if (abs_u <= 0x33000000u) {
        out_u = sign; // <= 2^-25 rounds to +-0.0f in IEEE binary16 RTE
    } else {
        const uint32_t exp      = abs_u >> 23;
        const uint32_t m        = (abs_u & 0x007fffffu) | 0x00800000u;
        const uint32_t shift    = 126u - exp; // in [14, 24]
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem      = m & ((1u << shift) - 1u);
        uint32_t q              = m >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) {
            ++q;
        }
        const float mag = static_cast<float>(q) * (1.0f / 16777216.0f);
        uint32_t mag_u = 0;
        std::memcpy(&mag_u, &mag, sizeof(mag_u));
        out_u = sign | mag_u;
    }
    float res = 0.0f;
    std::memcpy(&res, &out_u, sizeof(res));
    return res;
}

struct ggml_sycl_graph_shape_key {
    const void * first_node = nullptr;
    int          n_nodes    = 0;
    int64_t      fne[4]     = { 0, 0, 0, 0 }; // first compute node ne[0..3]
    int64_t      lne[4]     = { 0, 0, 0, 0 }; // last compute node ne[0..3]

    bool operator==(const ggml_sycl_graph_shape_key & o) const {
        return first_node == o.first_node && n_nodes == o.n_nodes &&
               fne[0] == o.fne[0] && fne[1] == o.fne[1] && fne[2] == o.fne[2] && fne[3] == o.fne[3] &&
               lne[0] == o.lne[0] && lne[1] == o.lne[1] && lne[2] == o.lne[2] && lne[3] == o.lne[3];
    }
};

struct ggml_sycl_graph_shape_key_hash {
    size_t operator()(const ggml_sycl_graph_shape_key & k) const noexcept {
        size_t h = std::hash<const void *>{}(k.first_node);
        auto mix = [&](uint64_t v) {
            h ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(k.n_nodes));
        for (int d = 0; d < 4; ++d) { mix(static_cast<uint64_t>(k.fne[d])); }
        for (int d = 0; d < 4; ++d) { mix(static_cast<uint64_t>(k.lne[d])); }
        return h;
    }
};

static inline ggml_sycl_graph_shape_key ggml_sycl_compute_graph_shape_key(
        const ggml_cgraph * cgraph, bool key_by_shape) {
    ggml_sycl_graph_shape_key key;
    if (!cgraph || cgraph->n_nodes <= 0) {
        return key;
    }
    key.first_node = cgraph->nodes[0];
    if (key_by_shape) {
        key.n_nodes = cgraph->n_nodes;
        const ggml_tensor * first_comp = nullptr;
        const ggml_tensor * last_comp  = nullptr;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n && (n->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_sycl_hc_is_view_or_noop(n)) {
                if (!first_comp) { first_comp = n; }
                last_comp = n;
            }
        }
        if (first_comp) {
            for (int d = 0; d < 4; ++d) { key.fne[d] = first_comp->ne[d]; }
        }
        if (last_comp) {
            for (int d = 0; d < 4; ++d) { key.lne[d] = last_comp->ne[d]; }
        }
    }
    return key;
}

// Bounded LRU + timeout-swept SYCL graph cache table (pure C++, unit-tested directly).
// Entry must expose `int64_t last_used_time`.
template <typename Entry>
struct ggml_sycl_graph_lru_cache {
    static constexpr size_t DEFAULT_MAX_ENTRIES = 64;
    static constexpr size_t MAX_ALLOWED_ENTRIES = 256;

    size_t max_entries = DEFAULT_MAX_ENTRIES;
    std::unordered_map<ggml_sycl_graph_shape_key, std::unique_ptr<Entry>, ggml_sycl_graph_shape_key_hash> entries;
    int64_t last_eviction_sweep = 0;

    static int64_t clamp_timeout_us(int timeout_s) {
        const int clamped_s = std::max(1, timeout_s);
        return static_cast<int64_t>(clamped_s) * 1000000LL;
    }

    Entry * lookup(const ggml_sycl_graph_shape_key & key, int64_t now_us, int timeout_s) {
        const int64_t eviction_timeout_us = clamp_timeout_us(timeout_s);
        if (now_us - last_eviction_sweep >= eviction_timeout_us / 2) {
            last_eviction_sweep = now_us;
            for (auto it = entries.begin(); it != entries.end(); ) {
                if (now_us - it->second->last_used_time >= eviction_timeout_us) {
                    it = entries.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto it = entries.find(key);
        if (it == entries.end()) {
            const size_t cap = std::max<size_t>(1, max_entries);
            while (entries.size() >= cap) {
                auto oldest = entries.begin();
                for (auto jt = entries.begin(); jt != entries.end(); ++jt) {
                    if (jt->second->last_used_time < oldest->second->last_used_time) {
                        oldest = jt;
                    }
                }
                entries.erase(oldest);
            }
            it = entries.emplace(key, std::make_unique<Entry>()).first;
        }
        it->second->last_used_time = now_us;
        return it->second.get();
    }

    size_t size() const { return entries.size(); }
    void clear() { entries.clear(); }
};

// Pure-C++ graph node snapshot & invalidation check (shared by ggml_sycl_graph_update_required and unit tests).
struct ggml_sycl_graph_node_props {
    ggml_tensor node;
    void *      node_src_data_ptrs[GGML_MAX_SRC];
    int64_t     node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
    size_t      node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
};

static_assert(std::is_trivial<ggml_sycl_graph_node_props>::value, "ggml_sycl_graph_node_props must be trivial");

template <typename Allocator>
static inline bool ggml_sycl_graph_props_update_required(
        uint64_t & cached_uid,
        std::vector<ggml_sycl_graph_node_props, Allocator> & cached_props,
        const ggml_cgraph * cgraph) {
    bool res = false;

    if (cgraph->uid != 0 && cgraph->uid == cached_uid) {
        GGML_ASSERT((int) cached_props.size() == cgraph->n_nodes);
        return false;
    }

    if ((int) cached_props.size() != cgraph->n_nodes) {
        res = true;
        cached_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_sycl_graph_node_props prop = {};
        std::memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                std::memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                std::memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || std::memcmp(&cached_props[i], &prop, sizeof(prop)) != 0) {
            cached_props[i] = prop;
            res = true;
        }
    }

    // A failed resize must leave the previous UID and properties paired for retry.
    cached_uid = cgraph->uid;
    return res;
}


// Pure-C++ SYCL graph compatibility cache & transition-deduplicated log state machine.
// Controlled by GGML_SYCL_GRAPH_COMPAT_CACHE:
//   0 (default): legacy per-uid scan and per-context INFO flip-flop log.
//   1: cache compatibility verdict per (graph entry, topology fingerprint), emit INFO at most
//      once per context for enabled and once for disabled, and DEBUG only when a cached entry's
//      own verdict changes.
//   2: same as 1, plus latch permanent non-graph fallback for the context on the first
//      incompatible graph seen.
enum class ggml_sycl_graph_compat_log_kind : int {
    NONE           = 0,
    INFO_ENABLED   = 1,
    INFO_DISABLED  = 2,
    DEBUG_ENABLED  = 3,
    DEBUG_DISABLED = 4,
};

struct ggml_sycl_graph_compat_entry_state {
    bool     has_verdict    = false;
    bool     compatible     = false;
    uint64_t compatible_uid = 0;
    uint64_t topology_fp    = 0;
};

struct ggml_sycl_graph_compat_ctx_state {
    bool     has_legacy_verdict   = false;
    bool     legacy_compatible    = false;
    bool     logged_any_enabled   = false;
    bool     logged_any_disabled  = false;
    bool     permanently_disabled = false;
    bool     logged_fallback      = false;
    bool     logged_alloc_fallback = false;
    uint64_t fallback_count       = 0;
};

struct ggml_sycl_graph_compat_decision {
    bool                            need_scan = false;
    bool                            use_graph = false;
    ggml_sycl_graph_compat_log_kind log_kind  = ggml_sycl_graph_compat_log_kind::NONE;
};

static inline int ggml_sycl_graph_compat_clamp_mode(int mode) {
    if (mode < 0) { return 0; }
    if (mode > 2) { return 2; }
    return mode;
}

static inline uint64_t ggml_sycl_fnv1a_mix(uint64_t h, uint64_t v) {
    for (int b = 0; b < 8; ++b) {
        h ^= (v >> (b * 8)) & 0xffULL;
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t ggml_sycl_fnv1a_mix_bytes(uint64_t h, const void * data, size_t nbytes) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

using ggml_sycl_graph_node_extra_fn = uint64_t (*)(const ggml_tensor * node, void * user);

// Deterministic, pointer-value-free graph topology fingerprint covering:
// - all cgraph->nodes[] slots including view/noop nodes (RESHAPE view_offs/OUTPUT, window distances k <= node_idx + 8),
// - producer DAG edges and consumer fan-out via canonical node indices (and sequential encounter IDs for external tensors),
// - tensor type/shape/strides/flags/op_params, and backend-specific node_extra_fn bits for compute nodes.
struct ggml_sycl_topo_id_table {
    struct slot {
        const ggml_tensor * ptr = nullptr;
        uint64_t            id  = 0;
        uint32_t            gen = 0;
    };
    std::vector<slot> slots;
    uint32_t          gen     = 1;
    uint32_t          used    = 0;
    uint64_t          next_id = 1; // 0 reserved for nullptr

    static uint64_t hash_ptr(const ggml_tensor * p) {
        uint64_t x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
        x = (x >> 4) * 11400714819323198485ULL;
        return x ^ (x >> 32);
    }

    void reset(size_t min_cap) {
        size_t cap = 64;
        while (cap < min_cap) {
            cap <<= 1;
        }
        if (slots.size() < cap) {
            slots.assign(cap, slot{});
            gen = 1;
        } else {
            ++gen;
            if (gen == 0) {
                for (auto & s : slots) {
                    s.gen = 0;
                }
                gen = 1;
            }
        }
        used    = 0;
        next_id = 1;
    }

    void grow_rehash() {
        const size_t new_cap = slots.size() << 1;
        std::vector<slot> next(new_cap, slot{});
        const size_t mask = new_cap - 1;
        for (const auto & s : slots) {
            if (s.gen != gen) {
                continue;
            }
            size_t idx = static_cast<size_t>(hash_ptr(s.ptr)) & mask;
            while (next[idx].gen == gen) {
                idx = (idx + 1) & mask;
            }
            next[idx] = s;
        }
        slots.swap(next);
    }

    void register_node(const ggml_tensor * p, uint64_t node_idx) {
        if (!p) {
            return;
        }
        if (static_cast<size_t>(used) * 3 >= slots.size() * 2) {
            grow_rehash();
        }
        const size_t mask = slots.size() - 1;
        size_t idx = static_cast<size_t>(hash_ptr(p)) & mask;
        while (slots[idx].gen == gen) {
            if (slots[idx].ptr == p) {
                return;
            }
            idx = (idx + 1) & mask;
        }
        // Tag bit 0 = 0 denotes an in-graph node index.
        slots[idx] = slot{ p, ((node_idx + 1ULL) << 1), gen };
        ++used;
    }

    uint64_t resolve(const ggml_tensor * p) {
        if (!p) {
            return 0;
        }
        if (static_cast<size_t>(used) * 3 >= slots.size() * 2) {
            grow_rehash();
        }
        const size_t mask = slots.size() - 1;
        size_t idx = static_cast<size_t>(hash_ptr(p)) & mask;
        while (slots[idx].gen == gen) {
            if (slots[idx].ptr == p) {
                return slots[idx].id;
            }
            idx = (idx + 1) & mask;
        }
        // Tag bit 0 = 1 denotes an external (non-node) tensor assigned sequentially by first encounter.
        const uint64_t id = (next_id++ << 1) | 1ULL;
        slots[idx] = slot{ p, id, gen };
        ++used;
        return id;
    }
};

static inline uint64_t ggml_sycl_compute_graph_topology_fp(
        const ggml_cgraph * cgraph,
        uint64_t config_bits,
        ggml_sycl_graph_node_extra_fn node_extra_fn = nullptr,
        void * user = nullptr) {
    uint64_t h = 14695981039346656037ULL;
    h = ggml_sycl_fnv1a_mix(h, config_bits);
    if (!cgraph || cgraph->n_nodes <= 0) {
        return ggml_sycl_fnv1a_mix(h, 0);
    }

    thread_local ggml_sycl_topo_id_table ids;
    ids.reset(static_cast<size_t>(cgraph->n_nodes) * 4ULL);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ids.register_node(cgraph->nodes[i], static_cast<uint64_t>(i));
    }

    int n_compute = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(i));
        if (!n) {
            h = ggml_sycl_fnv1a_mix(h, 0ULL);
            continue;
        }
        const bool is_compute = (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
        const bool is_view    = ggml_sycl_hc_is_view_or_noop(n);
        if (is_compute && !is_view) {
            ++n_compute;
        }
        const uint64_t kind_bits = 1ULL | (is_compute ? 2ULL : 0ULL) | (is_view ? 4ULL : 0ULL);
        h = ggml_sycl_fnv1a_mix(h, kind_bits);
        h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(n->op));
        h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(n->type));
        h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(n->flags));
        h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(n->view_offs));
        h = ggml_sycl_fnv1a_mix(h, ids.resolve(n->view_src));
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(n->ne[d]));
            h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(n->nb[d]));
        }
        h = ggml_sycl_fnv1a_mix_bytes(h, n->op_params, sizeof(n->op_params));
        uint64_t src_mask = 0;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = n->src[j];
            if (!s) {
                continue;
            }
            src_mask |= (1ULL << j);
            h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(j));
            h = ggml_sycl_fnv1a_mix(h, ids.resolve(s));
            h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(s->type));
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(s->ne[d]));
                h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(s->nb[d]));
            }
        }
        h = ggml_sycl_fnv1a_mix(h, src_mask);
        if (node_extra_fn && is_compute && !is_view) {
            h = ggml_sycl_fnv1a_mix(h, node_extra_fn(n, user));
        }
    }
    h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(cgraph->n_nodes));
    h = ggml_sycl_fnv1a_mix(h, static_cast<uint64_t>(n_compute));
    return h;
}

// --- recording recovery: begin (engine/tools/test_sycl_graph_recovery.py extracts this block)
// True only on a thread that is recording a SYCL graph it can recover from
// (GGML_SYCL_GRAPH_COMPAT_CACHE 1 or 2). Set by ggml_sycl_graph_record_with_unwind().
inline thread_local bool ggml_sycl_graph_recovering = false;

struct ggml_sycl_graph_recovering_scope {
    const bool previous;
    explicit ggml_sycl_graph_recovering_scope(bool recovering) : previous(ggml_sycl_graph_recovering) {
        ggml_sycl_graph_recovering = recovering;
    }
    ~ggml_sycl_graph_recovering_scope() { ggml_sycl_graph_recovering = previous; }
};

// Must be the first statement of every ggml-sycl catch block that would end the process, so the
// error reaches the recording recovery instead. Does nothing outside a recoverable recording.
#define GGML_SYCL_RETHROW_IF_RECOVERING() \
    do { if (ggml_sycl_graph_recovering) { throw; } } while (0)

// Runs begin_fn() -> body_fn() -> end_fn() with exception-safe recording unwind.
// Legacy mode retries end on SYCL errors and propagates all other errors.
// - On SyclEx at any point in this scope: unwinds end_unwind_fn() if still recording,
//   invokes log_fn(), and returns false so the caller disables graphs for the key and falls back to eager.
// - On std::exception / unknown (...) while recording == true: unwinds end_unwind_fn() safely
//   in a nested try/catch (...), invokes log_fn(), and returns false.
// - On non-SyclEx exceptions while recording == false: rethrows so errors outside recording
//   are never swallowed.
// Outside legacy mode body_fn() runs with ggml_sycl_graph_recovering set.
template <typename SyclEx, typename BeginFn, typename BodyFn, typename EndFn, typename EndUnwindFn, typename LogFn>
static inline bool ggml_sycl_graph_record_with_unwind(
        BeginFn && begin_fn,
        BodyFn && body_fn,
        EndFn && end_fn,
        EndUnwindFn && end_unwind_fn,
        LogFn && log_fn,
        bool legacy = false) {
    bool recording  = false;
    bool end_called = false;
    auto unwind = [&]() noexcept {
        if (recording && !end_called) {
            end_called = true;
            recording  = false;
            try {
                end_unwind_fn();
            } catch (...) {
            }
        } else {
            recording = false;
        }
    };
    try {
        begin_fn();
        recording = true;
        {
            const ggml_sycl_graph_recovering_scope scope(!legacy);
            body_fn();
        }
        end_called = true;
        end_fn();
        recording = false;
        return true;
    } catch (SyclEx const & e) {
        if (legacy) {
            if (recording) {
                try {
                    end_unwind_fn();
                } catch (SyclEx const &) {
                }
            }
            throw;
        }
        unwind();
        log_fn(e.what());
        return false;
    } catch (std::exception const & e) {
        if (legacy || !recording) {
            throw;
        }
        unwind();
        log_fn(e.what());
        return false;
    } catch (...) {
        if (legacy || !recording) {
            throw;
        }
        unwind();
        log_fn("unknown exception");
        return false;
    }
}

// --- recording recovery: end

static inline ggml_sycl_graph_compat_decision ggml_sycl_graph_compat_decide(
        int mode,
        bool device_graph_support,
        ggml_sycl_graph_compat_ctx_state & ctx_state,
        ggml_sycl_graph_compat_entry_state * entry_state,
        uint64_t cgraph_uid,
        uint64_t topology_fp,
        bool has_nodes) {
    ggml_sycl_graph_compat_decision out;
    const int m = ggml_sycl_graph_compat_clamp_mode(mode);

    if (!device_graph_support) {
        if (m == 0) {
            if (!ctx_state.has_legacy_verdict || ctx_state.legacy_compatible) {
                ctx_state.has_legacy_verdict = true;
                ctx_state.legacy_compatible  = false;
                out.log_kind = ggml_sycl_graph_compat_log_kind::INFO_DISABLED;
            }
        } else {
            ctx_state.permanently_disabled = true;
            if (!ctx_state.logged_any_disabled) {
                ctx_state.logged_any_disabled = true;
                out.log_kind = ggml_sycl_graph_compat_log_kind::INFO_DISABLED;
            }
        }
        return out;
    }

    if (!has_nodes || !entry_state) {
        return out;
    }

    if (m == 0) {
        if (cgraph_uid == 0 || cgraph_uid != entry_state->compatible_uid) {
            out.need_scan = true;
        } else {
            out.use_graph = entry_state->compatible;
        }
        return out;
    }

    if (m >= 2 && ctx_state.permanently_disabled) {
        out.need_scan = false;
        out.use_graph = false;
        return out;
    }

    if (entry_state->has_verdict && entry_state->topology_fp == topology_fp) {
        entry_state->compatible_uid = cgraph_uid;
        out.need_scan = false;
        out.use_graph = entry_state->compatible;
        return out;
    }

    out.need_scan = true;
    return out;
}

static inline ggml_sycl_graph_compat_log_kind ggml_sycl_graph_compat_record_scan(
        int mode,
        ggml_sycl_graph_compat_ctx_state & ctx_state,
        ggml_sycl_graph_compat_entry_state & entry_state,
        uint64_t cgraph_uid,
        uint64_t post_topology_fp,
        bool compatible) {
    const int m = ggml_sycl_graph_compat_clamp_mode(mode);

    if (m == 0) {
        entry_state.has_verdict    = true;
        entry_state.compatible_uid = cgraph_uid;
        entry_state.compatible     = compatible;
        if (!ctx_state.has_legacy_verdict || ctx_state.legacy_compatible != compatible) {
            ctx_state.has_legacy_verdict = true;
            ctx_state.legacy_compatible  = compatible;
            return compatible ? ggml_sycl_graph_compat_log_kind::INFO_ENABLED
                              : ggml_sycl_graph_compat_log_kind::INFO_DISABLED;
        }
        return ggml_sycl_graph_compat_log_kind::NONE;
    }

    const bool had_prev = entry_state.has_verdict;
    const bool prev_ok  = entry_state.compatible;

    entry_state.has_verdict    = true;
    entry_state.compatible_uid = cgraph_uid;
    entry_state.topology_fp    = post_topology_fp;
    entry_state.compatible     = compatible;

    if (!compatible) {
        if (m >= 2) {
            ctx_state.permanently_disabled = true;
        }
        if (!ctx_state.logged_any_disabled) {
            ctx_state.logged_any_disabled = true;
            return ggml_sycl_graph_compat_log_kind::INFO_DISABLED;
        }
        if (had_prev && prev_ok) {
            return ggml_sycl_graph_compat_log_kind::DEBUG_DISABLED;
        }
        return ggml_sycl_graph_compat_log_kind::NONE;
    }

    if (!ctx_state.logged_any_enabled) {
        ctx_state.logged_any_enabled = true;
        return ggml_sycl_graph_compat_log_kind::INFO_ENABLED;
    }
    if (had_prev && !prev_ok) {
        return ggml_sycl_graph_compat_log_kind::DEBUG_ENABLED;
    }
    return ggml_sycl_graph_compat_log_kind::NONE;
}

#endif // GGML_SYCL_HC_MATCH_HPP
